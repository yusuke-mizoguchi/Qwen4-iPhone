// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Local GGUF files that the app can read. Supply every text shard in order.
public struct QwenModelFiles: Sendable {
    public let textShards: [URL]
    public let visionProjector: URL?

    public init(textShards: [URL], visionProjector: URL? = nil) throws {
        guard !textShards.isEmpty,
              textShards.allSatisfy(\.isFileURL),
              Set(textShards).count == textShards.count,
              visionProjector?.isFileURL != false else {
            throw QwenSessionError.invalidModelFiles
        }
        self.textShards = textShards
        self.visionProjector = visionProjector
    }
}

/// A conversation message. One user message per request can include a photo.
public struct QwenMessage: Sendable {
    enum Role: String, Sendable {
        case system, user, assistant
    }

    let role: Role
    let text: String
    let image: URL?

    public static func system(_ text: String) -> Self {
        Self(role: .system, text: text, image: nil)
    }

    public static func user(_ text: String, image: URL? = nil) -> Self {
        Self(role: .user, text: text, image: image)
    }

    public static func assistant(_ text: String) -> Self {
        Self(role: .assistant, text: text, image: nil)
    }
}

public enum QwenContext: Int, Sendable {
    case tokens512 = 512
    case tokens1024 = 1024
    case tokens1536 = 1536
    case tokens2048 = 2048
    case tokens4K = 4096
    case tokens8K = 8192
    case tokens16K = 16384
    case tokens32K = 32768
    case tokens64K = 65536
    /// Experimental 131,072-token context using 8-bit KV caches.
    case tokens128K = 131072
}

public enum QwenImageSize: Int, Sendable {
    case px256 = 256
    case px384 = 384
    case px512 = 512
    case px768 = 768
}

/// Generation settings. Image size is the photo's maximum edge in pixels.
public struct QwenOptions: Sendable {
    public var context: QwenContext
    public var maxOutputTokens: Int
    public var imageSize: QwenImageSize
    public var thinking: Bool
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var minP: Double
    public var repeatPenalty: Double
    public var repeatWindow: Int
    /// Experimental: draft tokens with the model's MTP layer and verify them in one batch.
    /// Changing it reloads the model.
    public var speculative: Bool

    public init(
        context: QwenContext = .tokens2048,
        maxOutputTokens: Int = 256,
        imageSize: QwenImageSize = .px384,
        thinking: Bool = false,
        temperature: Double = 0.7,
        topP: Double = 0.9,
        topK: Int = 40,
        minP: Double = 0.05,
        repeatPenalty: Double = 1.1,
        repeatWindow: Int = 128,
        speculative: Bool = false
    ) {
        self.context = context
        self.maxOutputTokens = maxOutputTokens
        self.imageSize = imageSize
        self.thinking = thinking
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repeatPenalty = repeatPenalty
        self.repeatWindow = repeatWindow
        self.speculative = speculative
    }

    func validate() throws {
        guard (1...2048).contains(maxOutputTokens),
              (0...2).contains(temperature),
              topP > 0, topP <= 1,
              (0...Int(Int32.max)).contains(topK),
              (0...1).contains(minP),
              (1...2).contains(repeatPenalty),
              (0...512).contains(repeatWindow) else {
            throw QwenSessionError.invalidOptions
        }
    }
}

public struct QwenResponse: Sendable {
    public let text: String
    public let inputTokens: Int
    public let cachedTokens: Int
    public let outputTokens: Int
    public let contextLength: Int
    public let prefillSeconds: Double
    public let firstTokenSeconds: Double?
    public let decodeSeconds: Double
    public let reachedOutputLimit: Bool
    /// Speculative decoding only: drafted tokens and how many of them were kept.
    public let draftTokens: Int?
    public let acceptedTokens: Int?
    /// Why MTP speculative decoding did not run for this reply, when it was requested.
    public let speculativeNote: String?

    public var decodeTokensPerSecond: Double {
        decodeSeconds > 0 ? Double(outputTokens) / decodeSeconds : 0
    }

    init(text: String, metrics: [AnyHashable: Any]) throws {
        guard let inputTokens = metrics["inputTokens"] as? Int,
              let cachedTokens = metrics["cachedTokens"] as? Int,
              let outputTokens = metrics["outputTokens"] as? Int,
              let contextLength = metrics["context"] as? Int,
              let prefillMs = metrics["prefillMs"] as? Double,
              let firstTokenMs = metrics["firstTokenMs"] as? Double,
              let decodeMs = metrics["decodeMs"] as? Double,
              let reachedOutputLimit = metrics["limitReached"] as? Bool else {
            throw QwenSessionError.invalidRuntimeResponse
        }
        self.text = text
        self.inputTokens = inputTokens
        self.cachedTokens = cachedTokens
        self.outputTokens = outputTokens
        self.contextLength = contextLength
        self.prefillSeconds = prefillMs / 1000
        self.firstTokenSeconds = firstTokenMs > 0 ? firstTokenMs / 1000 : nil
        self.decodeSeconds = decodeMs / 1000
        self.reachedOutputLimit = reachedOutputLimit
        self.draftTokens = metrics["draftTokens"] as? Int
        self.acceptedTokens = metrics["acceptedTokens"] as? Int
        let note = metrics["speculativeNote"] as? String
        self.speculativeNote = (note?.isEmpty ?? true) ? nil : note
    }
}

public enum QwenSessionError: LocalizedError, Equatable, Sendable {
    case invalidModelFiles
    case emptyConversation
    case multipleImages
    case invalidImageURL
    case missingVisionProjector
    case invalidOptions
    case invalidRuntimeResponse

    public var errorDescription: String? {
        switch self {
        case .invalidModelFiles: "Supply one or more distinct local GGUF text files and, optionally, a local vision projector."
        case .emptyConversation: "Supply a message or a photo to generate a reply."
        case .multipleImages: "Supply at most one photo per request."
        case .invalidImageURL: "Supply a local file URL for the photo."
        case .missingVisionProjector: "Supply a compatible mmproj GGUF to use photos."
        case .invalidOptions: "One or more generation settings are out of range."
        case .invalidRuntimeResponse: "The runtime did not return generation metrics."
        }
    }
}
