// SPDX-License-Identifier: Apache-2.0

import Foundation
import Synchronization
internal import PocketQwenNative

/// An on-device Qwen4 model session. Reuse a single session across turns.
public final class QwenSession: @unchecked Sendable {
    public let model: QwenModelFiles

    // The native runtime is accessed only on this queue.
    private let queue = DispatchQueue(label: "PocketQwen.inference", qos: .userInitiated)
    private let runtime = QwenRuntime()

    public init(model: QwenModelFiles) {
        self.model = model
    }

    /// Load the context and, if provided, prepare a prompt for reuse.
    public func prepare(
        _ messages: [QwenMessage] = [],
        options: QwenOptions = .init()
    ) async throws {
        try await perform { [self] runtime, cancellation in
            let request = try makeRequest(messages, options: options)
            try runtime.prepare(request, shouldContinue: { !cancellation.isCancelled })
        }
    }

    /// Generate a reply from the supplied conversation.
    ///
    /// `onToken` receives text in order on a background queue. Cancel the
    /// calling task to stop generation.
    public func generate(
        _ messages: [QwenMessage],
        options: QwenOptions = .init(),
        onToken: @escaping @Sendable (String) -> Void = { _ in }
    ) async throws -> QwenResponse {
        try await perform { [self] runtime, cancellation in
            guard messages.contains(where: { $0.image != nil || !$0.text.isEmpty }) else {
                throw QwenSessionError.emptyConversation
            }
            let request = try makeRequest(messages, options: options)
            var text = ""
            let metrics = try runtime.generate(
                request,
                shouldContinue: { !cancellation.isCancelled },
                onToken: { chunk in
                    text.append(chunk)
                    onToken(chunk)
                }
            )
            return try QwenResponse(text: text, metrics: metrics)
        }
    }

    /// Free model memory after queued work completes. The session can be used again.
    public func release() async {
        await withCheckedContinuation { continuation in
            queue.async { [self] in
                autoreleasepool { runtime.releaseModel() }
                continuation.resume()
            }
        }
    }

    private func makeRequest(_ messages: [QwenMessage], options: QwenOptions) throws -> [String: Any] {
        try options.validate()
        var request: [String: Any] = [
            "model": model.textShards.map(\.path),
            "messages": messages.map { ["role": $0.role.rawValue, "content": $0.text] },
            "context": options.context.rawValue,
            "maxTokens": options.maxOutputTokens,
            "imageDimension": options.imageSize.rawValue,
            "thinking": options.thinking,
            "temperature": options.temperature,
            "topP": options.topP,
            "topK": options.topK,
            "minP": options.minP,
            "repeatPenalty": options.repeatPenalty,
            "repeatWindow": options.repeatWindow,
            "speculative": options.speculative,
        ]
        let photoMessages = messages.indices.filter { messages[$0].image != nil }
        guard photoMessages.count <= 1 else { throw QwenSessionError.multipleImages }
        if let index = photoMessages.first, let image = messages[index].image {
            guard image.isFileURL else { throw QwenSessionError.invalidImageURL }
            guard let projector = model.visionProjector else {
                throw QwenSessionError.missingVisionProjector
            }
            request["image"] = image.path
            request["imageIndex"] = index
            request["projector"] = projector.path
        }
        return request
    }

    private func perform<T: Sendable>(
        _ operation: @escaping @Sendable (QwenRuntime, Cancellation) throws -> T
    ) async throws -> T {
        let cancellation = Cancellation()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                queue.async { [self] in
                    do {
                        try cancellation.check()
                        let result = try autoreleasepool { try operation(runtime, cancellation) }
                        try cancellation.check()
                        continuation.resume(returning: result)
                    } catch {
                        continuation.resume(throwing: cancellation.isCancelled ? CancellationError() : error)
                    }
                }
            }
        } onCancel: {
            cancellation.cancel()
        }
    }
}

private final class Cancellation: Sendable {
    private let cancelled = Mutex(false)

    var isCancelled: Bool { cancelled.withLock { $0 } }

    func cancel() {
        cancelled.withLock { $0 = true }
    }

    func check() throws {
        if isCancelled { throw CancellationError() }
    }
}
