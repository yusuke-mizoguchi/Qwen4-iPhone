// Adapted from StackChan Pet Talk's iOS TextBridge for Qwen4 text and vision.
// Copyright 2026 StackChan Pet Talk contributors
// SPDX-License-Identifier: Apache-2.0

#import "QwenRuntime.h"
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <TargetConditionals.h>
#import <os/proc.h>

#include "chat.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

extern "C" const char *ggml_metal_get_last_error();
extern "C" void ggml_metal_clear_last_error();

// The vendored factory also links a GPT-OSS graph with this optional app hook.
// The Qwen4 runtime never installs that hook.
extern "C" void stackchan_flash_moe_register_slot_tensor(int, const char *, ggml_tensor *) {}

namespace {
// Diagnostics: keep the last runtime warnings so a load failure can show them.
std::mutex gDiagMutex;
std::string gDiagLog;
void diagAppend(const char *text) {
  std::lock_guard<std::mutex> lock(gDiagMutex);
  gDiagLog += text;
  if (gDiagLog.size() > 1200) gDiagLog.erase(0, gDiagLog.size() - 1200);
}
std::string diagTake() {
  std::lock_guard<std::mutex> lock(gDiagMutex);
  std::string out;
  out.swap(gDiagLog);
  return out;
}

using Clock = std::chrono::steady_clock;
constexpr uint64_t GiB = 1024ULL * 1024 * 1024;
constexpr int MaxFP16Context = 65536;
constexpr int MaxContext = 131072;
constexpr int MaxReplyTokens = 2048;
constexpr int Threads = 4;
// MTP speculative decoding: draft tokens per verification step.
constexpr int DraftMax = 3;
constexpr int MaxImageDimension = 768;
constexpr int VisionTokenLimit = (MaxImageDimension / 32) * (MaxImageDimension / 32);

double millisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string stringValue(id value) {
  if (![value isKindOfClass:NSString.class]) return {};
  NSData *bytes = [value dataUsingEncoding:NSUTF8StringEncoding];
  return bytes.length == 0 ? std::string() :
      std::string(static_cast<const char *>(bytes.bytes), bytes.length);
}

std::vector<std::string> modelPaths(id value) {
  if (![value isKindOfClass:NSArray.class]) {
    const auto path = stringValue(value);
    if (path.empty()) return {};
    return {path};
  }
  std::vector<std::string> paths;
  for (id file in (NSArray *)value) {
    auto path = stringValue(file);
    if (path.empty()) return {};
    paths.push_back(std::move(path));
  }
  return paths;
}

NSString *nativeString(const std::string &value) {
  return [[NSString alloc] initWithBytes:value.data() length:value.size()
                              encoding:NSUTF8StringEncoding] ?: @"";
}

bool fail(NSError **error, QwenError code, NSString *message) {
  if (error) {
    *error = [NSError errorWithDomain:@"qwen_runtime" code:code
                             userInfo:@{NSLocalizedDescriptionKey: message}];
  }
  return false;
}

bool metalFailure(NSError **error, QwenError code, NSString *message) {
  const char *metalError = ggml_metal_get_last_error();
  return fail(error, code, metalError && *metalError
      ? [message stringByAppendingFormat:@" Metal: %s", metalError] : message);
}

// A token may contain only the first bytes of a UTF-8 character.
std::string takeUtf8Text(std::string &pending, bool finished) {
  std::string text;
  size_t offset = 0;
  while (offset < pending.size()) {
    const auto lead = static_cast<unsigned char>(pending[offset]);
    const size_t width = lead < 0x80 ? 1
        : lead >= 0xc2 && lead <= 0xdf ? 2
        : lead >= 0xe0 && lead <= 0xef ? 3
        : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
    size_t consumed = 1;
    while (consumed < width && offset + consumed < pending.size()) {
      const auto byte = static_cast<unsigned char>(pending[offset + consumed]);
      if ((byte & 0xc0) != 0x80 ||
          (consumed == 1 && ((lead == 0xe0 && byte < 0xa0) ||
                             (lead == 0xed && byte >= 0xa0) ||
                             (lead == 0xf0 && byte < 0x90) ||
                             (lead == 0xf4 && byte >= 0x90)))) break;
      ++consumed;
    }
    if (consumed == width) {
      text.append(pending, offset, width);
    } else if (width != 0 && offset + consumed == pending.size() && !finished) {
      break;
    } else {
      text.append("\xef\xbf\xbd");
    }
    offset += consumed;
  }
  pending.erase(0, offset);
  return text;
}

using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;

// ImageIO decodes only a thumbnail, applies EXIF orientation, and reads
// formats such as HEIC without allocating the original image in memory.
Bitmap loadThumbnail(const std::string &path, int dimension) {
  NSURL *url = [NSURL fileURLWithPath:nativeString(path)];
  auto source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
  if (!source) return {nullptr, mtmd_bitmap_free};
  NSDictionary *options = @{
    (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
    (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
    (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @(dimension),
  };
  auto thumbnail = CGImageSourceCreateThumbnailAtIndex(
      source, 0, (__bridge CFDictionaryRef)options);
  CFRelease(source);
  if (!thumbnail) return {nullptr, mtmd_bitmap_free};

  const size_t width = CGImageGetWidth(thumbnail);
  const size_t height = CGImageGetHeight(thumbnail);
  std::vector<unsigned char> rgba(width * height * 4);
  auto colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  auto canvas = CGBitmapContextCreate(rgba.data(), width, height, 8, width * 4,
      colorSpace, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
  CGColorSpaceRelease(colorSpace);
  if (canvas) {
    const CGRect frame = CGRectMake(0, 0, width, height);
    CGContextSetRGBFillColor(canvas, 1, 1, 1, 1);
    CGContextFillRect(canvas, frame);
    CGContextDrawImage(canvas, frame, thumbnail);
    CGContextRelease(canvas);
  }
  CGImageRelease(thumbnail);
  if (!canvas) return {nullptr, mtmd_bitmap_free};

  std::vector<unsigned char> rgb(width * height * 3);
  for (size_t i = 0; i < width * height; i++) {
    std::memcpy(rgb.data() + i * 3, rgba.data() + i * 4, 3);
  }
  return {mtmd_bitmap_init(width, height, rgb.data()), mtmd_bitmap_free};
}

struct ImageInput {
  std::string path;
  std::string projector;
  std::string projectorVersion;
  int dimension;
  bool operator==(const ImageInput &other) const {
    return path == other.path && projector == other.projector &&
        projectorVersion == other.projectorVersion && dimension == other.dimension;
  }
};

struct Prefix {
  std::vector<uint8_t> state;
  std::vector<llama_token> text;
  std::string prompt;
  ImageInput image = {};
  int positions = 0;
  int cells = 0;
};

bool extendsTokens(const std::vector<llama_token> &tokens, const std::vector<llama_token> &prefix) {
  return !prefix.empty() && tokens.size() > prefix.size() &&
      std::equal(prefix.begin(), prefix.end(), tokens.begin());
}

struct Session {
  llama_model *model = nullptr;
  llama_context *context = nullptr;
  common_chat_templates_ptr templates;
  mtmd_context *projector = nullptr;
  const llama_vocab *vocab = nullptr;
  std::vector<std::string> modelPaths;
  std::string modelVersion;
  bool useQ8Cache = false;
  // MTP speculative decoding (experimental): the model was loaded with its MTP layer.
  bool mtpLoaded = false;
  bool mtpRequested = false;
  llama_context *draftContext = nullptr;
  common_speculative *speculative = nullptr;
  // Why speculative decoding is not running, shown under the reply.
  std::string mtpNote;
  std::string projectorPath;
  std::string projectorVersion;
  llama_batch batch = {};
  int batchSize = 0;
  int requestedBatch = 0;
  int requestedContext = 0;
  int batchLimit = 128;
  int positions = 0;
  int cells = 0;
  int cachedCells = 0;
  std::vector<llama_token> liveTokens;
  Prefix prefix;

  ~Session() {
    clearContext();
    templates.reset();
    if (model) llama_model_free(model);
  }

  void clearProjector() {
    if (projector) mtmd_free(projector);
    projector = nullptr;
    projectorPath.clear();
    projectorVersion.clear();
  }

  void clearContext() {
    clearProjector();
    if (speculative) common_speculative_free(speculative);
    speculative = nullptr;
    if (draftContext) llama_free(draftContext);
    draftContext = nullptr;
    if (context) llama_free(context);
    context = nullptr;
    if (batchSize) llama_batch_free(batch);
    batch = {};
    batchSize = 0;
    prefix = {};
    liveTokens.clear();
    positions = cells = cachedCells = 0;
  }

  void resetSequence() {
    liveTokens.clear();
    llama_synchronize(context);
    llama_memory_clear(llama_get_memory(context), true);
    if (draftContext) llama_memory_clear(llama_get_memory(draftContext), true);
    positions = cells = cachedCells = 0;
  }

  void savePrefix(const std::string &prompt, const ImageInput &image) {
    // A restored target state would leave the MTP context out of step.
    if (speculative) return;
    const size_t size = llama_state_seq_get_size(context, 0);
    if (!size) return;
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    if (os_proc_available_memory() < size + GiB / 2) return;
#endif
    prefix = {};
    std::vector<uint8_t> state(size);
    const size_t written = llama_state_seq_get_data(context, state.data(), size, 0);
    if (!written) return;
    state.resize(written);
    prefix = {std::move(state), liveTokens, prompt, image, positions, cells};
  }

  bool restorePrefix() {
    resetSequence();
    if (llama_state_seq_set_data(context, prefix.state.data(), prefix.state.size(), 0) == 0) {
      resetSequence();
      prefix = {};
      return false;
    }
    positions = prefix.positions;
    cells = cachedCells = prefix.cells;
    liveTokens = prefix.text;
    return true;
  }

  bool fits(int count, int advance, NSError **error) const {
    const int limit = static_cast<int>(llama_n_ctx(context));
    return (cells + count < limit && positions + advance < limit) ||
        fail(error, QwenErrorContextFull, @"The prompt and image exceed the context. Use a smaller image or a shorter conversation.");
  }

  bool decodeTokens(const std::vector<llama_token> &tokens, size_t skip,
                    QwenShouldContinue shouldContinue, NSError **error) {
    const int count = static_cast<int>(tokens.size() - skip);
    if (count == 0) return fail(error, QwenErrorPrompt, @"The prompt contains no tokens.");
    if (!fits(count, count, error)) return false;
    for (size_t offset = skip; offset < tokens.size();) {
      if (!shouldContinue()) return false;
      const int size = static_cast<int>(std::min<size_t>(batchSize, tokens.size() - offset));
      batch.n_tokens = size;
      for (int i = 0; i < size; i++) {
        batch.token[i] = tokens[offset + i];
        batch.pos[i] = positions + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == size - 1;
      }
      ggml_metal_clear_last_error();
      if (llama_decode(context, batch) != 0) {
        return metalFailure(error, QwenErrorDecode, @"Could not evaluate Qwen4 tokens.");
      }
      if (speculative && !common_speculative_process(speculative, batch)) {
        return fail(error, QwenErrorDecode, @"Could not update the MTP draft.");
      }
      positions += size;
      cells += size;
      offset += size;
    }
    llama_synchronize(context);
    return shouldContinue();
  }

  bool evaluateImage(const std::string &prompt, const ImageInput &image,
                     QwenShouldContinue shouldContinue, NSError **error) {
    if (image.projector.empty()) return fail(error, QwenErrorImage, @"Download the vision model first.");
    if (projectorPath != image.projector || projectorVersion != image.projectorVersion) clearProjector();
    if (!projector) {
      auto params = mtmd_context_params_default();
      params.use_gpu = true;
      params.n_threads = Threads;
      params.media_marker = mtmd_default_marker();
      params.warmup = false;
      params.image_max_tokens = VisionTokenLimit;
      ggml_metal_clear_last_error();
      projector = mtmd_init_from_file(image.projector.c_str(), model, params);
      if (!projector) return metalFailure(error, QwenErrorImage, @"Could not load the vision model.");
      projectorPath = image.projector;
      projectorVersion = image.projectorVersion;
    }
    if (!shouldContinue()) return false;
    auto bitmap = loadThumbnail(image.path, image.dimension);
    if (!bitmap) return fail(error, QwenErrorImage, @"Could not open this photo.");
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    if (!chunks) return fail(error, QwenErrorMemory, @"Could not allocate the image input.");
    const mtmd_bitmap *bitmaps[] = {bitmap.get()};
    mtmd_input_text input = {prompt.data(), prompt.size(), true, true};
    if (mtmd_tokenize(projector, chunks.get(), &input, bitmaps, 1) != 0) {
      return fail(error, QwenErrorImage, @"Could not tokenize the photo and prompt.");
    }
    const int tokens = static_cast<int>(mtmd_helper_get_n_tokens(chunks.get()));
    const int advances = mtmd_helper_get_n_pos(chunks.get());
    if (!fits(tokens, advances, error) || !shouldContinue()) return false;
    bool nonCausal = false;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); i++) {
      nonCausal |= mtmd_decode_use_non_causal(projector, mtmd_input_chunks_get(chunks.get(), i));
    }
    llama_pos newPast = positions;
    ggml_metal_clear_last_error();
    const int result = nonCausal
        ? mtmd_helper_eval_chunks(projector, context, chunks.get(), positions, 0, batchSize, true, &newPast)
        : mtmd_helper_eval_qwen4_chunks(projector, context, chunks.get(), positions, batchSize, &newPast);
    if (result != 0) return metalFailure(error, QwenErrorDecode, @"Could not evaluate the photo with Qwen4.");
    llama_synchronize(context);
    positions = newPast;
    cells += tokens;
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    if (os_proc_available_memory() < GiB) clearProjector();
#endif
    return shouldContinue();
  }

  bool evaluate(const std::string &prompt, const ImageInput &image,
                QwenShouldContinue shouldContinue, NSError **error) {
    cachedCells = 0;
    if (!image.path.empty()) {
      if (!prefix.state.empty() && prefix.image == image && prompt.size() > prefix.prompt.size() &&
          prompt.compare(0, prefix.prompt.size(), prefix.prompt) == 0 && restorePrefix()) {
        const auto suffix = common_tokenize(vocab, prompt.substr(prefix.prompt.size()), false, true);
        return decodeTokens(suffix, 0, shouldContinue, error);
      }
      resetSequence();
      return evaluateImage(prompt, image, shouldContinue, error);
    }

    auto tokens = common_tokenize(vocab, prompt, true, true);
    size_t skip = 0;
    const bool livePrefix = liveTokens.size() == static_cast<size_t>(positions) &&
        llama_memory_seq_pos_max(llama_get_memory(context), 0) == positions - 1 &&
        extendsTokens(tokens, liveTokens);
    if (livePrefix) {
      skip = liveTokens.size();
      cachedCells = static_cast<int>(skip);
    } else if (!prefix.state.empty() && prefix.image.path.empty() &&
               extendsTokens(tokens, prefix.text) && restorePrefix()) {
      skip = prefix.text.size();
    } else {
      resetSequence();
    }
    if (!decodeTokens(tokens, skip, shouldContinue, error)) return false;
    liveTokens = std::move(tokens);
    return true;
  }
};

ImageInput imageInput(NSDictionary *request) {
  const int dimension = [request[@"imageDimension"] intValue];
  return {stringValue(request[@"image"]), stringValue(request[@"projector"]),
          stringValue(request[@"projectorVersion"]),
          std::clamp(dimension > 0 ? dimension : 384, 256, MaxImageDimension)};
}

std::string formatPrompt(Session &state, NSArray *messages, int imageIndex,
                         bool thinking, bool generation, const std::string &suffixMarker = {}) {
  const std::string marker = mtmd_default_marker();
  common_chat_templates_inputs inputs;
  inputs.use_jinja = true;
  inputs.add_generation_prompt = generation;
  inputs.enable_thinking = thinking;
  inputs.chat_template_kwargs["enable_thinking"] = thinking ? "true" : "false";
  inputs.chat_template_kwargs["reasoning_effort"] = thinking ? "\"low\"" : "\"off\"";
  for (NSUInteger i = 0; i < messages.count; i++) {
    NSDictionary *item = messages[i];
    common_chat_msg message;
    message.role = stringValue(item[@"role"]);
    message.content = stringValue(item[@"content"]);
    for (size_t offset = message.content.find(marker); offset != std::string::npos;
         offset = message.content.find(marker, offset + 1)) {
      message.content.replace(offset, marker.size(), "[photo]");
    }
    if (i == static_cast<NSUInteger>(imageIndex)) {
      message.content = marker + "\n" + (suffixMarker.empty() ? message.content : suffixMarker);
    }
    if (!message.role.empty() && !message.content.empty()) inputs.messages.push_back(std::move(message));
  }
  auto result = common_chat_templates_apply(state.templates.get(), inputs);
  constexpr auto reasoningPrefix = "<think>";
  const auto last = result.prompt.find_last_not_of(" \r\n\t");
  const bool endsInThinking = last != std::string::npos && last >= 6 &&
      result.prompt.compare(last - 6, 7, reasoningPrefix) == 0;
  if (!thinking && generation && endsInThinking) result.prompt.append("\n</think>\n\n");
  return result.prompt;
}

std::unique_ptr<Session> loadModel(const std::vector<std::string> &paths, int requestedBatch, bool useQ8Cache,
                                   bool useMTP, QwenShouldContinue shouldContinue, NSError **error) {
#if TARGET_OS_SIMULATOR
  fail(error, QwenErrorUnsupportedDevice, @"Run inference on a physical iPhone.");
  return nullptr;
#else
#if TARGET_OS_IOS
  const uint64_t available = os_proc_available_memory();
#else
  const uint64_t available = NSProcessInfo.processInfo.physicalMemory;
#endif
  static dispatch_once_t token;
  dispatch_once(&token, ^{
    llama_log_set([](ggml_log_level level, const char *text, void *) {
      if (level >= GGML_LOG_LEVEL_WARN && text) {
        NSLog(@"Qwen runtime: %s", text);
        diagAppend(text);
      }
    }, nullptr);
    // Experiment switch: an Info.plist key set at packaging time turns off the
    // Metal 4 tensor kernels so their output can be compared with the classic path.
    if ([[NSBundle.mainBundle objectForInfoDictionaryKey:@"QwenMetalTensorDisable"] boolValue]) {
      setenv("GGML_METAL_TENSOR_DISABLE", "1", 1);
    }
    llama_backend_init();
  });
  const auto metal = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
  if (!metal) {
    fail(error, QwenErrorUnsupportedDevice, @"Could not initialize Metal.");
    return nullptr;
  }
  auto state = std::make_unique<Session>();
  state->useQ8Cache = useQ8Cache;
  state->mtpLoaded = useMTP;
  int expertWindow = 16;
  if (available >= 7 * GiB) expertWindow = 32;
  else if (available >= 6 * GiB || (requestedBatch <= 256 && available >= 5 * GiB + 3 * GiB / 4)) expertWindow = 24;
  else if (available >= 5 * GiB + GiB / 2) expertWindow = 20;

  if (available >= 5 * GiB + 3 * GiB / 4) state->batchLimit = 512;
  else if (available >= 5 * GiB + GiB / 2) state->batchLimit = 256;
  else if (available >= 5 * GiB + 3 * GiB / 8) state->batchLimit = 128;
  else state->batchLimit = available >= 5 * GiB + GiB / 4 ? 64 : 32;

  ggml_backend_dev_t devices[] = {metal, nullptr};
  auto params = llama_model_default_params();
  params.devices = devices;
  params.n_gpu_layers = 999;
  params.load_mode = LLAMA_LOAD_MODE_MMAP;
  params.use_extra_bufts = false;
  params.load_mtp = useMTP;
  params.moe_gguf_decode_window = useQ8Cache ? 16 : expertWindow;
  params.progress_callback = [](float, void *data) -> bool {
    return ((__bridge QwenShouldContinue)data)();
  };
  params.progress_callback_user_data = (__bridge void *)shouldContinue;
  ggml_metal_clear_last_error();
  diagTake();
  if (paths.size() == 1) {
    state->model = llama_model_load_from_file(paths.front().c_str(), params);
  } else {
    std::vector<const char *> splits;
    splits.reserve(paths.size());
    for (const auto &path : paths) splits.push_back(path.c_str());
    // The shared shard keeps its original name on disk.
    state->model = llama_model_load_from_splits(splits.data(), splits.size(), params);
  }
  if (!state->model) {
    const std::string log = diagTake();
    NSString *diag = [NSString stringWithFormat:
        @"Could not open the Qwen4 model. [diag avail=%llu MB, files=%zu] %s",
        (unsigned long long)(available / (1024 * 1024)), paths.size(), log.c_str()];
    if (shouldContinue()) metalFailure(error, QwenErrorLoad, diag);
    return nullptr;
  }
  const int architectureSize = 32;
  char architecture[architectureSize] = {};
  if (llama_model_meta_val_str(state->model, "general.architecture", architecture, architectureSize) < 0 ||
      std::strcmp(architecture, "qwen4exp") != 0) {
    fail(error, QwenErrorLoad, @"These files are not the supported Qwen4 GGUF.");
    return nullptr;
  }
  state->modelPaths = paths;
  state->vocab = llama_model_get_vocab(state->model);
  state->templates = common_chat_templates_init(state->model, "");
  return state;
#endif
}

// Creates the MTP draft context and speculative driver. On any failure the session keeps
// ordinary one-token decoding, so the switch can never make a reply impossible.
std::string diagTail(size_t limit = 240) {
  std::string log = diagTake();
  while (!log.empty() && (log.back() == '\n' || log.back() == ' ')) log.pop_back();
  if (log.size() > limit) log.erase(0, log.size() - limit);
  return log;
}

void setUpSpeculative(Session &state) {
  state.mtpNote.clear();
  diagTake();
  if (llama_model_n_layer_nextn(state.model) <= 0) {
    state.mtpNote = "model has no MTP layer";
    return;
  }
  const auto rollback = common_context_can_seq_rm(state.context);
  llama_memory_clear(llama_get_memory(state.context), true);
  if (rollback != COMMON_CONTEXT_SEQ_RM_TYPE_PART && rollback != COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
    state.mtpNote = "context cannot roll back drafts";
    return;
  }
  auto params = llama_context_default_params();
  params.n_ctx = llama_n_ctx(state.context);
  params.n_batch = params.n_ubatch = state.batchSize;
  params.n_threads = params.n_threads_batch = Threads;
  params.n_rs_seq = DraftMax;
  const auto limits = common_speculative_get_output_limits(state.batchSize, 1, DraftMax);
  params.n_outputs_max = limits.total;
  params.n_outputs_max_per_seq = limits.per_seq;
  params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
  params.ctx_other = state.context;
  state.draftContext = llama_init_from_model(state.model, params);
  if (!state.draftContext) {
    state.mtpNote = "draft context failed: " + diagTail();
    return;
  }
  common_params_speculative speculative;
  speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
  speculative.draft.n_max = DraftMax;
  speculative.draft.n_min = 0;
  speculative.draft.ctx_tgt = state.context;
  speculative.draft.ctx_dft = state.draftContext;
  state.speculative = common_speculative_init(speculative, 1);
  if (!state.speculative) {
    llama_free(state.draftContext);
    state.draftContext = nullptr;
    state.mtpNote = "speculative init failed: " + diagTail();
  }
}

bool initializeContext(Session &state, int contextSize, int batchSize, NSError **error) {
  if (state.context && state.requestedContext == contextSize && state.requestedBatch == batchSize) {
    return true;
  }
  state.clearContext();
  const int requested = std::min({state.batchLimit, batchSize, contextSize});
  int candidate = requested;
  // With the MTP layer loaded, first try a context that can roll back drafts; if that cannot be
  // allocated, fall back to an ordinary context so the model stays usable, and keep the reason.
  bool withMTP = state.mtpLoaded;
  diagTake();
  while (true) {
    auto params = llama_context_default_params();
    params.n_ctx = contextSize;
    params.n_batch = params.n_ubatch = candidate;
    params.n_threads = params.n_threads_batch = Threads;
    if (withMTP) {
      params.n_rs_seq = DraftMax;
      const auto limits = common_speculative_get_output_limits(candidate, 1, DraftMax);
      params.n_outputs_max = limits.total;
      params.n_outputs_max_per_seq = limits.per_seq;
    }
    if (state.useQ8Cache) {
      params.type_k = params.type_v = GGML_TYPE_Q8_0;
      params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    ggml_metal_clear_last_error();
    state.context = llama_init_from_model(state.model, params);
    if (state.context) {
      state.batch = llama_batch_init(candidate, 0, 1);
      state.batchSize = candidate;
      state.requestedContext = contextSize;
      state.requestedBatch = batchSize;
      if (withMTP) setUpSpeculative(state);
      return true;
    }
    if (candidate > 32) {
      candidate = candidate > 64 ? 64 : 32;
      continue;
    }
    if (withMTP) {
#if TARGET_OS_IOS
      const auto availableMB = (unsigned long long)(os_proc_available_memory() / (1024 * 1024));
#else
      const unsigned long long availableMB = 0;
#endif
      state.mtpNote = "MTP context failed (avail " + std::to_string(availableMB) + " MB): " + diagTail();
      withMTP = false;
      candidate = requested;
      continue;
    }
    break;
  }
  const std::string log = diagTail(400);
  return metalFailure(error, QwenErrorMemory, [NSString stringWithFormat:
      @"Could not allocate the Qwen4 context. Try a smaller context or close other apps. %s", log.c_str()]);
}

// Generates with MTP speculative decoding: the MTP head drafts up to DraftMax tokens,
// the target verifies them in one batch and keeps the matching prefix. The sampler
// decides every kept token, so the reply follows the same sampling as one-token decoding.
NSDictionary *generateSpeculative(Session &state, NSDictionary *request, int maxTokens, int limit,
                                  Clock::time_point start, double prefillMs, int inputTokens,
                                  QwenShouldContinue shouldContinue, QwenTokenHandler onToken, NSError **error) {
  common_params_sampling params;
  params.temp = [request[@"temperature"] floatValue];
  params.top_k = [request[@"topK"] intValue];
  params.top_p = [request[@"topP"] floatValue];
  params.min_p = [request[@"minP"] floatValue];
  params.penalty_last_n = [request[@"repeatWindow"] intValue];
  params.penalty_repeat = [request[@"repeatPenalty"] floatValue];
  params.seed = LLAMA_DEFAULT_SEED;
  std::unique_ptr<common_sampler, decltype(&common_sampler_free)> sampler(
      common_sampler_init(state.model, params), common_sampler_free);
  if (!sampler) {
    fail(error, QwenErrorDecode, @"Could not create the Qwen4 sampler.");
    return nil;
  }
  const auto decodeStart = Clock::now();
  double firstTokenMs = 0;
  std::string pending;
  int generated = 0;
  int drafted = 0;
  int accepted = 0;
  auto emit = [&](llama_token token) -> bool {
    if (llama_vocab_is_eog(state.vocab, token)) return false;
    char piece[512];
    const int length = llama_token_to_piece(state.vocab, token, piece, sizeof(piece), 0, true);
    if (length > 0) pending.append(piece, length);
    const auto text = takeUtf8Text(pending, false);
    if (!text.empty()) {
      if (firstTokenMs == 0) firstTokenMs = millisecondsSince(start);
      onToken(nativeString(text));
    }
    generated++;
    return true;
  };

  llama_token last = common_sampler_sample(sampler.get(), state.context, -1);
  common_sampler_accept(sampler.get(), last, true);
  llama_tokens history = state.liveTokens;
  common_speculative_begin(state.speculative, 0, history);
  bool done = !emit(last);
  llama_tokens draft;
  auto *targetMemory = llama_get_memory(state.context);
  auto *draftMemory = llama_get_memory(state.draftContext);
  while (!done && generated < maxTokens && shouldContinue()) {
    @autoreleasepool {
      const int room = std::min({limit - state.positions - 2, maxTokens - generated - 1, DraftMax,
                                 state.batchSize - 1});
      draft.clear();
      if (room > 0) {
        auto &draftParams = common_speculative_get_draft_params(state.speculative, 0);
        draftParams = {true, room, state.positions, last, &history, &draft};
        common_speculative_draft(state.speculative);
        llama_memory_seq_rm(draftMemory, 0, state.positions, -1);
        if (static_cast<int>(draft.size()) > room) draft.resize(room);
      }
      const int count = 1 + static_cast<int>(draft.size());
      state.batch.n_tokens = count;
      for (int i = 0; i < count; i++) {
        state.batch.token[i] = i == 0 ? last : draft[i - 1];
        state.batch.pos[i] = state.positions + i;
        state.batch.n_seq_id[i] = 1;
        state.batch.seq_id[i][0] = 0;
        state.batch.logits[i] = true;
      }
      ggml_metal_clear_last_error();
      if (llama_decode(state.context, state.batch) != 0) {
        state.resetSequence();
        metalFailure(error, QwenErrorDecode, @"Could not decode Qwen4 draft tokens.");
        return nil;
      }
      if (!common_speculative_process(state.speculative, state.batch)) {
        state.resetSequence();
        fail(error, QwenErrorDecode, @"Could not update the MTP draft.");
        return nil;
      }
      const auto ids = common_sampler_sample_and_accept_n(sampler.get(), state.context, draft);
      if (ids.empty()) {
        state.resetSequence();
        fail(error, QwenErrorDecode, @"Qwen4 returned no token.");
        return nil;
      }
      common_speculative_accept(state.speculative, 0, static_cast<uint16_t>(ids.size() - 1));
      drafted += static_cast<int>(draft.size());
      accepted += static_cast<int>(ids.size()) - 1;
      // The cache now holds `last` and the accepted drafts; the final id is not decoded yet.
      history.push_back(last);
      state.liveTokens.push_back(last);
      for (size_t i = 0; i + 1 < ids.size(); i++) {
        history.push_back(ids[i]);
        state.liveTokens.push_back(ids[i]);
      }
      state.positions += static_cast<int>(ids.size());
      state.cells += static_cast<int>(ids.size());
      llama_memory_seq_rm(targetMemory, 0, state.positions, -1);
      llama_memory_seq_rm(draftMemory, 0, state.positions, -1);
      for (const auto id : ids) {
        last = id;
        if (!emit(id) || generated >= maxTokens) { done = true; break; }
      }
    }
  }
  llama_synchronize(state.context);
  if (!shouldContinue()) {
    state.resetSequence();
    return nil;
  }
  const auto tail = takeUtf8Text(pending, true);
  if (!tail.empty()) onToken(nativeString(tail));
  return @{@"inputTokens": @(inputTokens), @"cachedTokens": @(state.cachedCells),
           @"outputTokens": @(generated), @"prefillMs": @(prefillMs), @"firstTokenMs": @(firstTokenMs),
           @"decodeMs": @(millisecondsSince(decodeStart)), @"context": @(limit),
           @"limitReached": @(generated >= maxTokens),
           @"draftTokens": @(drafted), @"acceptedTokens": @(accepted)};
}

}  // namespace

@implementation QwenRuntime {
  std::unique_ptr<Session> _session;
}

- (BOOL)open:(NSDictionary *)request image:(const ImageInput &)image
    shouldContinue:(QwenShouldContinue)shouldContinue error:(NSError **)error {
  const auto paths = modelPaths(request[@"model"]);
  if (paths.empty()) return fail(error, QwenErrorLoad, @"Download the text model first.");
  auto version = stringValue(request[@"modelVersion"]);
  const int contextSize = std::clamp([request[@"context"] intValue], 512, MaxContext);
  const bool useQ8Cache = contextSize > MaxFP16Context;
  const bool useMTP = [request[@"speculative"] boolValue] && !useQ8Cache;
  const int batchSize = contextSize > 2048 || image.path.empty()
      ? 128 : image.dimension == MaxImageDimension ? 512 : 256;
  // The model load sets the per-layer Expert cache window.
  if (!_session || _session->modelPaths != paths || _session->modelVersion != version ||
      _session->useQ8Cache != useQ8Cache || _session->mtpRequested != useMTP) {
    _session.reset();
    NSError *__autoreleasing mtpError = nil;
    _session = loadModel(paths, batchSize, useQ8Cache, useMTP, shouldContinue, useMTP ? &mtpError : error);
    if (!_session && useMTP && shouldContinue()) {
      // Never let the experimental switch make the model unusable: load it without MTP.
      std::string why = mtpError.localizedDescription.UTF8String ?: "";
      if (why.size() > 240) why.erase(0, why.size() - 240);
      _session = loadModel(paths, batchSize, useQ8Cache, false, shouldContinue, error);
      if (_session) _session->mtpNote = "load with MTP failed: " + why;
    }
    if (_session) {
      _session->modelVersion = std::move(version);
      _session->mtpRequested = useMTP;
    }
  }
  return _session && shouldContinue() && initializeContext(*_session, contextSize, batchSize, error);
}

- (BOOL)prepare:(NSDictionary *)request
    shouldContinue:(QwenShouldContinue)shouldContinue error:(NSError **)error {
  try {
    const auto image = imageInput(request);
    if (![self open:request image:image shouldContinue:shouldContinue error:error]) return NO;
    auto &state = *_session;
    NSArray *messages = request[@"messages"];
    const bool thinking = [request[@"thinking"] boolValue];
    if (messages.count == 0) return YES;
    const bool withImage = !image.path.empty();
    const int imageIndex = withImage ? [request[@"imageIndex"] intValue] : -1;
    const std::string sentinel = "PocketQwenImagePrefix_7a20";
    auto prompt = formatPrompt(state, messages, imageIndex, thinking, withImage, withImage ? sentinel : "");
    if (withImage) {
      const auto offset = prompt.find(sentinel);
      if (offset == std::string::npos) return fail(error, QwenErrorPrompt, @"Could not prepare the photo prompt.");
      prompt.resize(offset);
    }
    if (prompt.empty() || (!state.prefix.state.empty() && state.prefix.image == image && state.prefix.prompt == prompt)) return YES;
    if (!state.evaluate(prompt, image, shouldContinue, error)) {
      state.resetSequence();
      return NO;
    }
    state.savePrefix(prompt, image);
    return YES;
  } catch (const std::exception &) {
    return fail(error, QwenErrorPrompt, @"Could not prepare the Qwen4 prompt.");
  }
}

- (NSDictionary *)generate:(NSDictionary *)request
             shouldContinue:(QwenShouldContinue)shouldContinue
                    onToken:(QwenTokenHandler)onToken error:(NSError **)error {
  try {
    const auto image = imageInput(request);
    const auto start = Clock::now();
    if (![self open:request image:image shouldContinue:shouldContinue error:error]) return nil;
    const auto prefillStart = Clock::now();
    auto &state = *_session;
    const bool thinking = [request[@"thinking"] boolValue];
    const auto prompt = formatPrompt(state, request[@"messages"],
        image.path.empty() ? -1 : [request[@"imageIndex"] intValue], thinking, true);
    if (!state.evaluate(prompt, image, shouldContinue, error)) {
      state.resetSequence();
      return nil;
    }
    const int inputTokens = state.cells;
    const double prefillMs = millisecondsSince(prefillStart);
    const auto decodeStart = Clock::now();
    double firstTokenMs = 0;
    const int limit = static_cast<int>(llama_n_ctx(state.context));
    const int maxTokens = std::min({limit - state.cells, limit - state.positions,
                                  std::clamp([request[@"maxTokens"] intValue], 1, MaxReplyTokens)});
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    const float temperature = [request[@"temperature"] floatValue];
    if (temperature <= 0) {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(
          llama_vocab_n_tokens(state.vocab), [request[@"repeatWindow"] intValue],
          [request[@"repeatPenalty"] floatValue], 0, 0));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k([request[@"topK"] intValue]));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p([request[@"topP"] floatValue], 1));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_min_p([request[@"minP"] floatValue], 1));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    const auto promptEnd = prompt.find_last_not_of(" \r\n\t");
    if (thinking && promptEnd != std::string::npos && promptEnd >= 6 &&
        prompt.compare(promptEnd - 6, 7, "<think>") == 0) onToken(@"<think>\n");

    std::string speculativeNote;
    if ([request[@"speculative"] boolValue]) {
      if (!state.mtpLoaded) {
        speculativeNote = state.useQ8Cache ? "long context (Q8 cache)"
            : state.mtpNote.empty() ? "model loaded without MTP" : state.mtpNote;
      }
      else if (!state.speculative) speculativeNote = state.mtpNote.empty() ? "not set up" : state.mtpNote;
      else if (!image.path.empty()) speculativeNote = "image input";
      else if (state.liveTokens.empty()) speculativeNote = "empty history";
    }
    if (state.speculative && image.path.empty() && !state.liveTokens.empty()) {
      return generateSpeculative(state, request, maxTokens, limit, start, prefillMs, inputTokens,
                                 shouldContinue, onToken, error);
    }

    std::string pending;
    int generated = 0;
    for (; generated < maxTokens && shouldContinue(); generated++) {
      @autoreleasepool {
        const auto token = llama_sampler_sample(sampler.get(), state.context, -1);
        if (llama_vocab_is_eog(state.vocab, token)) break;
        llama_sampler_accept(sampler.get(), token);
        char piece[512];
        const int length = llama_token_to_piece(state.vocab, token, piece, sizeof(piece), 0, true);
        if (length > 0) pending.append(piece, length);
        const auto text = takeUtf8Text(pending, false);
        if (!text.empty()) {
          if (firstTokenMs == 0) firstTokenMs = millisecondsSince(start);
          onToken(nativeString(text));
        }
        state.batch.n_tokens = 1;
        state.batch.token[0] = token;
        state.batch.pos[0] = state.positions;
        state.batch.n_seq_id[0] = 1;
        state.batch.seq_id[0][0] = 0;
        state.batch.logits[0] = true;
        ggml_metal_clear_last_error();
        if (llama_decode(state.context, state.batch) != 0) {
          state.resetSequence();
          metalFailure(error, QwenErrorDecode, @"Could not decode a Qwen4 token.");
          return nil;
        }
        state.positions++;
        state.cells++;
        if (!state.liveTokens.empty()) state.liveTokens.push_back(token);
      }
    }
    llama_synchronize(state.context);
    if (!shouldContinue()) {
      state.resetSequence();
      return nil;
    }
    const auto tail = takeUtf8Text(pending, true);
    if (!tail.empty()) onToken(nativeString(tail));
    return @{@"inputTokens": @(inputTokens), @"cachedTokens": @(state.cachedCells),
             @"outputTokens": @(generated), @"prefillMs": @(prefillMs), @"firstTokenMs": @(firstTokenMs),
             @"decodeMs": @(millisecondsSince(decodeStart)), @"context": @(limit),
             @"limitReached": @(generated == maxTokens),
             @"speculativeNote": nativeString(speculativeNote)};
  } catch (const std::exception &) {
    if (_session && _session->context) _session->resetSequence();
    fail(error, QwenErrorDecode, @"Qwen4 could not process the request.");
    return nil;
  }
}

- (void)releaseModel {
  _session.reset();
}
@end
