import AppKit
import CoreAudio
import Foundation
import SwiftUI

// MARK: - Server Catalog & Protocol Models

struct ASRModelInfo: Codable, Identifiable, Equatable, Hashable, Sendable {
    let id: String
    let label: String
    let shortName: String
    let engine: String
    let sizeGb: Double

    enum CodingKeys: String, CodingKey {
        case id
        case label
        case shortName = "short_name"
        case engine
        case sizeGb = "size_gb"
    }

    init(id: String, label: String, shortName: String, engine: String, sizeGb: Double) {
        self.id = id
        self.label = label
        self.shortName = shortName
        self.engine = engine
        self.sizeGb = sizeGb
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? id
        shortName = try c.decodeIfPresent(String.self, forKey: .shortName) ?? label
        engine = try c.decodeIfPresent(String.self, forKey: .engine) ?? "cohere"
        sizeGb = try c.decodeIfPresent(Double.self, forKey: .sizeGb) ?? 0.0
    }
}

struct LocalModelInfo: Codable, Identifiable, Equatable, Hashable, Sendable {
    let id: String
    let label: String
    let shortName: String
    let sizeGb: Double
    let contextTurns: Int

    enum CodingKeys: String, CodingKey {
        case id
        case label
        case shortName = "short_name"
        case sizeGb = "size_gb"
        case contextTurns = "context_turns"
    }

    init(id: String, label: String, shortName: String, sizeGb: Double, contextTurns: Int) {
        self.id = id
        self.label = label
        self.shortName = shortName
        self.sizeGb = sizeGb
        self.contextTurns = contextTurns
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? id
        shortName = try c.decodeIfPresent(String.self, forKey: .shortName) ?? label
        sizeGb = try c.decodeIfPresent(Double.self, forKey: .sizeGb) ?? 0.0
        contextTurns = try c.decodeIfPresent(Int.self, forKey: .contextTurns) ?? 3
    }
}

struct SourceLanguageInfo: Codable, Identifiable, Equatable, Hashable, Sendable {
    var id: String { code }
    let code: String
    let label: String
    let shortLabel: String

    enum CodingKeys: String, CodingKey {
        case code
        case id
        case label
        case name
        case shortLabel = "short_label"
        case shortName = "short_name"
        case short
    }

    init(code: String, label: String, shortLabel: String) {
        self.code = code
        self.label = label
        self.shortLabel = shortLabel
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedCode = try c.decodeIfPresent(String.self, forKey: .code)
            ?? c.decodeIfPresent(String.self, forKey: .id)
            ?? "ja"
        code = decodedCode
        label = try c.decodeIfPresent(String.self, forKey: .label)
            ?? c.decodeIfPresent(String.self, forKey: .name)
            ?? decodedCode.uppercased()
        shortLabel = try c.decodeIfPresent(String.self, forKey: .shortLabel)
            ?? c.decodeIfPresent(String.self, forKey: .shortName)
            ?? c.decodeIfPresent(String.self, forKey: .short)
            ?? decodedCode.uppercased()
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(code, forKey: .code)
        try c.encode(label, forKey: .label)
        try c.encode(shortLabel, forKey: .shortLabel)
    }
}

struct DomainPresetInfo: Codable, Identifiable, Equatable, Hashable, Sendable {
    let id: String
    let label: String
    let description: String
    let pauseSec: Double
    let maxChunkSec: Double
    let clauseRefinement: Bool

    enum CodingKeys: String, CodingKey {
        case id
        case label
        case name
        case description
        case pauseSec = "pause_sec"
        case maxChunkSec = "max_chunk_sec"
        case clauseRefinement = "clause_refinement"
    }

    init(
        id: String,
        label: String,
        description: String,
        pauseSec: Double,
        maxChunkSec: Double,
        clauseRefinement: Bool
    ) {
        self.id = id
        self.label = label
        self.description = description
        self.pauseSec = pauseSec
        self.maxChunkSec = maxChunkSec
        self.clauseRefinement = clauseRefinement
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        label = try c.decodeIfPresent(String.self, forKey: .label)
            ?? c.decodeIfPresent(String.self, forKey: .name)
            ?? id.capitalized
        description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        pauseSec = try c.decodeIfPresent(Double.self, forKey: .pauseSec) ?? 0.50
        maxChunkSec = try c.decodeIfPresent(Double.self, forKey: .maxChunkSec) ?? 6.0
        clauseRefinement = try c.decodeIfPresent(Bool.self, forKey: .clauseRefinement) ?? true
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(label, forKey: .label)
        try c.encode(description, forKey: .description)
        try c.encode(pauseSec, forKey: .pauseSec)
        try c.encode(maxChunkSec, forKey: .maxChunkSec)
        try c.encode(clauseRefinement, forKey: .clauseRefinement)
    }
}

struct ServerStatus: Codable, Equatable, Sendable {
    let type: String?
    let status: String?
    let state: String?
    let modelState: String?
    let modelLoaded: Bool?
    let asrBackend: String?
    let asrState: String?
    let asrModel: String?
    let asrModels: [ASRModelInfo]?
    let llmState: String?
    let llmModel: String?
    let localModels: [LocalModelInfo]?
    let vadBackend: String?
    let message: String?
    let error: String?
    let llmError: String?
    let sourceLang: String?
    let sourceLanguages: [SourceLanguageInfo]?
    let domainPreset: String?
    let domainPresets: [DomainPresetInfo]?

    var effectiveAsrState: String {
        asrState ?? state ?? modelState ?? "loading"
    }

    var effectiveLlmState: String {
        llmState ?? "loading"
    }

    enum CodingKeys: String, CodingKey {
        case type
        case status
        case state
        case modelState = "model_state"
        case modelLoaded = "model_loaded"
        case asrBackend = "asr_backend"
        case asrState = "asr_state"
        case asrModel = "asr_model"
        case asrModels = "asr_models"
        case llmState = "llm_state"
        case llmModel = "llm_model"
        case localModels = "local_models"
        case vadBackend = "vad_backend"
        case message
        case error
        case llmError = "llm_error"
        case sourceLang = "source_lang"
        case sourceLanguages = "source_languages"
        case domainPreset = "domain_preset"
        case domainPresets = "domain_presets"
    }
}

struct MemoryStats: Codable, Equatable, Sendable {
    let processRssMb: Double
    let mlxActiveMb: Double
    let mlxPeakMb: Double
    let mlxCacheMb: Double
    let llmLoaded: Bool
    let llmState: String
    let llmModel: String
    let activeConnections: Int
    let droppedChunks: Int

    enum CodingKeys: String, CodingKey {
        case processRssMb = "process_rss_mb"
        case mlxActiveMb = "mlx_active_mb"
        case mlxPeakMb = "mlx_peak_mb"
        case mlxCacheMb = "mlx_cache_mb"
        case llmLoaded = "llm_loaded"
        case llmState = "llm_state"
        case llmModel = "llm_model"
        case activeConnections = "active_connections"
        case droppedChunks = "dropped_chunks"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        processRssMb = try c.decodeIfPresent(Double.self, forKey: .processRssMb) ?? 0
        mlxActiveMb = try c.decodeIfPresent(Double.self, forKey: .mlxActiveMb) ?? 0
        mlxPeakMb = try c.decodeIfPresent(Double.self, forKey: .mlxPeakMb) ?? 0
        mlxCacheMb = try c.decodeIfPresent(Double.self, forKey: .mlxCacheMb) ?? 0
        llmLoaded = try c.decodeIfPresent(Bool.self, forKey: .llmLoaded) ?? false
        llmState = try c.decodeIfPresent(String.self, forKey: .llmState) ?? "unloaded"
        llmModel = try c.decodeIfPresent(String.self, forKey: .llmModel) ?? ""
        activeConnections = try c.decodeIfPresent(Int.self, forKey: .activeConnections) ?? 0
        droppedChunks = try c.decodeIfPresent(Int.self, forKey: .droppedChunks) ?? 0
    }
}

struct TranscriptEntry: Identifiable, Equatable, Sendable {
    let id: UUID
    let serverId: Int
    var elapsedSec: Double
    var src: String
    var zh: String
    var isProvisional: Bool
    var asrMs: Int
    var mtMs: Int
    let timestamp: Date

    init(
        id: UUID = UUID(),
        serverId: Int,
        elapsedSec: Double,
        src: String,
        zh: String,
        isProvisional: Bool = false,
        asrMs: Int = 0,
        mtMs: Int = 0,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.serverId = serverId
        self.elapsedSec = elapsedSec
        self.src = src
        self.zh = zh
        self.isProvisional = isProvisional
        self.asrMs = asrMs
        self.mtMs = mtMs
        self.timestamp = timestamp
    }
}

struct OverlaySubtitleLine: Equatable, Sendable {
    enum LineState: String, Codable, Sendable {
        case past
        case current
        case live
    }

    let zh: String
    let src: String
    let state: LineState
}

// MARK: - Fallback Catalogs Matching server.py

enum ServerCatalogs {
    static let fallbackASRModels: [ASRModelInfo] = [
        ASRModelInfo(
            id: "mlx-community/cohere-transcribe-2.0-nano-8bit",
            label: "Cohere Transcribe 2 Nano (Default · Ultra Fast · 0.5 GB)",
            shortName: "Cohere Nano",
            engine: "cohere",
            sizeGb: 0.5
        ),
        ASRModelInfo(
            id: "mlx-community/cohere-transcribe-2.0-8bit",
            label: "Cohere Transcribe 2 2B (High Accuracy · 2.4 GB)",
            shortName: "Cohere 2B",
            engine: "cohere",
            sizeGb: 2.4
        ),
        ASRModelInfo(
            id: "mlx-community/whisper-large-v3-turbo",
            label: "Whisper Large v3 Turbo (1.5 GB)",
            shortName: "Whisper v3 Turbo",
            engine: "whisper",
            sizeGb: 1.5
        ),
    ]

    static let fallbackLocalModels: [LocalModelInfo] = [
        LocalModelInfo(
            id: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
            label: "Qwen3-4B (Default · Ultra Fast · 2.3 GB)",
            shortName: "Qwen3-4B",
            sizeGb: 2.3,
            contextTurns: 4
        ),
        LocalModelInfo(
            id: "mlx-community/Qwen3.5-9B-4bit",
            label: "Qwen3.5-9B (Fast · 6.0 GB)",
            shortName: "Qwen3.5-9B",
            sizeGb: 6.0,
            contextTurns: 3
        ),
        LocalModelInfo(
            id: "mlx-community/Qwen3-14B-4bit",
            label: "Qwen3-14B (Best Quality · 8.3 GB)",
            shortName: "Qwen3-14B",
            sizeGb: 8.3,
            contextTurns: 2
        ),
    ]

    static let fallbackSourceLanguages: [SourceLanguageInfo] = [
        SourceLanguageInfo(code: "ja", label: "Japanese (日本語)", shortLabel: "JP"),
        SourceLanguageInfo(code: "auto", label: "Auto Detect", shortLabel: "AUTO"),
        SourceLanguageInfo(code: "en", label: "English", shortLabel: "EN"),
        SourceLanguageInfo(code: "ko", label: "Korean (한국어)", shortLabel: "KO"),
        SourceLanguageInfo(code: "zh", label: "Chinese (中文)", shortLabel: "ZH"),
        SourceLanguageInfo(code: "fr", label: "French (Français)", shortLabel: "FR"),
        SourceLanguageInfo(code: "de", label: "German (Deutsch)", shortLabel: "DE"),
        SourceLanguageInfo(code: "es", label: "Spanish (Español)", shortLabel: "ES"),
        SourceLanguageInfo(code: "it", label: "Italian (Italiano)", shortLabel: "IT"),
        SourceLanguageInfo(code: "pt", label: "Portuguese (Português)", shortLabel: "PT"),
        SourceLanguageInfo(code: "nl", label: "Dutch (Nederlands)", shortLabel: "NL"),
        SourceLanguageInfo(code: "pl", label: "Polish (Polski)", shortLabel: "PL"),
        SourceLanguageInfo(code: "el", label: "Greek (Ελληνικά)", shortLabel: "EL"),
        SourceLanguageInfo(code: "ar", label: "Arabic (العربية)", shortLabel: "AR"),
        SourceLanguageInfo(code: "vi", label: "Vietnamese (Tiếng Việt)", shortLabel: "VI"),
    ]

    static let fallbackDomainPresets: [DomainPresetInfo] = [
        DomainPresetInfo(
            id: "casual",
            label: "Casual / Stream",
            description: "Balanced responsiveness for vlogs, livestreams, and everyday conversation.",
            pauseSec: 0.50,
            maxChunkSec: 6.0,
            clauseRefinement: true
        ),
        DomainPresetInfo(
            id: "drama",
            label: "Drama / Anime",
            description: "Slightly tighter pause detection for rapid dialogue and emotional turns.",
            pauseSec: 0.42,
            maxChunkSec: 5.5,
            clauseRefinement: true
        ),
        DomainPresetInfo(
            id: "meeting",
            label: "Meeting / Lecture",
            description: "Longer pause tolerance for formal presentations and structured sentences.",
            pauseSec: 0.68,
            maxChunkSec: 7.5,
            clauseRefinement: true
        ),
    ]
}

// MARK: - Audio & UI Value Types

struct AudioProcessInfo: Identifiable, Equatable, Hashable {
    let id: String
    let bundleID: String
    let name: String
    let objectIDs: [AudioObjectID]
    let pids: [pid_t]
    let isRunningOutput: Bool
    let icon: NSImage?

    static func == (lhs: AudioProcessInfo, rhs: AudioProcessInfo) -> Bool {
        lhs.id == rhs.id &&
            lhs.bundleID == rhs.bundleID &&
            lhs.name == rhs.name &&
            lhs.objectIDs == rhs.objectIDs &&
            lhs.pids == rhs.pids &&
            lhs.isRunningOutput == rhs.isRunningOutput
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(id)
        hasher.combine(bundleID)
        hasher.combine(objectIDs)
    }
}

enum AudioSourceSelection: Equatable, Hashable {
    case systemAll
    case app(bundleID: String, name: String)
    case microphone

    var displayTitle: String {
        switch self {
        case .systemAll:
            return "System Audio (All Apps)"
        case .app(_, let name):
            return name
        case .microphone:
            return "Microphone"
        }
    }
}

enum SubtitleOpacityPreset: String, CaseIterable, Identifiable, Codable {
    case clear
    case tint
    case dark

    var id: String { rawValue }

    var buttonTitle: String {
        switch self {
        case .clear: return "Clear"
        case .tint: return "Tint"
        case .dark: return "Dark"
        }
    }

    var defaultOpacity: Double {
        switch self {
        case .clear: return 0.0
        case .tint: return 0.36
        case .dark: return 0.78
        }
    }

    var defaultBackgroundColorHex: String {
        switch self {
        case .clear, .tint: return "#000000"
        case .dark: return "#0B0E14"
        }
    }

    var next: SubtitleOpacityPreset {
        switch self {
        case .clear: return .tint
        case .tint: return .dark
        case .dark: return .clear
        }
    }
}

enum SubtitleFontWeight: String, CaseIterable, Identifiable, Codable {
    case regular
    case medium
    case semibold
    case bold
    case heavy

    var id: String { rawValue }

    var label: String {
        switch self {
        case .regular: return "Regular"
        case .medium: return "Medium"
        case .semibold: return "Semibold"
        case .bold: return "Bold"
        case .heavy: return "Heavy"
        }
    }

    var nsFontWeight: NSFont.Weight {
        switch self {
        case .regular: return .regular
        case .medium: return .medium
        case .semibold: return .semibold
        case .bold: return .bold
        case .heavy: return .heavy
        }
    }

    var swiftUIWeight: Font.Weight {
        switch self {
        case .regular: return .regular
        case .medium: return .medium
        case .semibold: return .semibold
        case .bold: return .bold
        case .heavy: return .heavy
        }
    }
}

// MARK: - Hex Color Helpers

extension NSColor {
    convenience init?(hex: String) {
        let cleaned = hex.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "#", with: "")
        guard cleaned.count == 6 || cleaned.count == 8,
              let value = UInt64(cleaned, radix: 16)
        else {
            return nil
        }

        if cleaned.count == 6 {
            let r = CGFloat((value >> 16) & 0xFF) / 255.0
            let g = CGFloat((value >> 8) & 0xFF) / 255.0
            let b = CGFloat(value & 0xFF) / 255.0
            self.init(srgbRed: r, green: g, blue: b, alpha: 1.0)
        } else {
            let r = CGFloat((value >> 24) & 0xFF) / 255.0
            let g = CGFloat((value >> 16) & 0xFF) / 255.0
            let b = CGFloat((value >> 8) & 0xFF) / 255.0
            let a = CGFloat(value & 0xFF) / 255.0
            self.init(srgbRed: r, green: g, blue: b, alpha: a)
        }
    }

    func toHexString(includeAlpha: Bool = false) -> String {
        guard let converted = usingColorSpace(.sRGB) else {
            return includeAlpha ? "#FFFFFF00" : "#FFFFFF"
        }
        let r = Int(round(max(0, min(1, converted.redComponent)) * 255))
        let g = Int(round(max(0, min(1, converted.greenComponent)) * 255))
        let b = Int(round(max(0, min(1, converted.blueComponent)) * 255))
        if includeAlpha {
            let a = Int(round(max(0, min(1, converted.alphaComponent)) * 255))
            return String(format: "#%02X%02X%02X%02X", r, g, b, a)
        }
        return String(format: "#%02X%02X%02X", r, g, b)
    }
}

extension Color {
    init(hex: String, fallback: Color = .white) {
        if let nsColor = NSColor(hex: hex) {
            self.init(nsColor: nsColor)
        } else {
            self = fallback
        }
    }

    func toHexString() -> String {
        NSColor(self).toHexString(includeAlpha: false)
    }
}
