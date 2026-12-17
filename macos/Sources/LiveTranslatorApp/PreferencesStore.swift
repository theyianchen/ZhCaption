import AppKit
import Combine
import Foundation
import SwiftUI

@MainActor
final class AppPreferences: ObservableObject {
    nonisolated static let suiteName = "com.jplivetranslator.macapp"

    private enum Keys {
        static let fontFamily = "subtitle.fontFamily"
        static let fontSize = "subtitle.fontSize"
        static let fontWeight = "subtitle.fontWeight"
        static let zhColorHex = "subtitle.zhColorHex"
        static let srcColorHex = "subtitle.srcColorHex"
        static let outlineColorHex = "subtitle.outlineColorHex"
        static let outlineWidth = "subtitle.outlineWidth"
        static let backgroundColorHex = "subtitle.backgroundColorHex"
        static let backgroundOpacity = "subtitle.backgroundOpacity"
        static let showSourceText = "subtitle.showSourceText"
        static let maxVisibleLines = "subtitle.maxVisibleLines"
        static let clickThrough = "subtitle.clickThrough"
        static let hideFromScreenShare = "subtitle.hideFromScreenShare"
        static let autoHideWhenSilent = "subtitle.autoHideWhenSilent"
        static let autoHideDelaySec = "subtitle.autoHideDelaySec"
        static let overlayFrame = "subtitle.overlayFrame"

        static let libraryModeMuteOutput = "audio.libraryModeMuteOutput"
        static let mixMicrophone = "audio.mixMicrophone"
        static let selectedSourceType = "audio.selectedSourceType"
        static let selectedAppBundleID = "audio.selectedAppBundleID"
        static let selectedAppName = "audio.selectedAppName"

        static let sourceLang = "mt.sourceLang"
        static let domainPreset = "mt.domainPreset"
        static let asrModel = "mt.asrModel"
        static let localModel = "mt.localModel"
        static let engine = "mt.engine"
        static let geminiModel = "mt.geminiModel"
        static let clauseRefinement = "mt.clauseRefinement"
        static let pauseSec = "mt.pauseSec"
        static let maxChunkSec = "mt.maxChunkSec"
        static let serverPort = "server.port"
    }

    static let curatedFontFamilies: [String] = [
        "PingFang TC",
        "PingFang SC",
        "Hiragino Sans",
        "Hiragino Maru Gothic ProN",
        "YuGothic",
        "Apple LiGothic",
        "BiauKaiHK",
        "SF Pro",
        "Helvetica Neue",
    ]

    let defaults: UserDefaults
    private var isRestoring = false

    // MARK: - Subtitle Style Properties

    @Published var fontFamily: String {
        didSet { save(fontFamily, key: Keys.fontFamily) }
    }

    @Published var fontSize: Double {
        didSet {
            let clamped = max(16.0, min(56.0, fontSize))
            if clamped != fontSize {
                fontSize = clamped
                return
            }
            save(clamped, key: Keys.fontSize)
        }
    }

    @Published var fontWeight: SubtitleFontWeight {
        didSet { save(fontWeight.rawValue, key: Keys.fontWeight) }
    }

    @Published var zhColorHex: String {
        didSet { save(zhColorHex, key: Keys.zhColorHex) }
    }

    @Published var srcColorHex: String {
        didSet { save(srcColorHex, key: Keys.srcColorHex) }
    }

    @Published var outlineColorHex: String {
        didSet { save(outlineColorHex, key: Keys.outlineColorHex) }
    }

    @Published var outlineWidth: Double {
        didSet {
            let clamped = max(0.0, min(6.0, outlineWidth))
            if clamped != outlineWidth {
                outlineWidth = clamped
                return
            }
            save(clamped, key: Keys.outlineWidth)
        }
    }

    @Published var backgroundColorHex: String {
        didSet { save(backgroundColorHex, key: Keys.backgroundColorHex) }
    }

    @Published var backgroundOpacity: Double {
        didSet {
            let clamped = max(0.0, min(0.95, backgroundOpacity))
            if clamped != backgroundOpacity {
                backgroundOpacity = clamped
                return
            }
            save(clamped, key: Keys.backgroundOpacity)
        }
    }

    @Published var showSourceText: Bool {
        didSet { save(showSourceText, key: Keys.showSourceText) }
    }

    @Published var maxVisibleLines: Int {
        didSet {
            let clamped = max(1, min(4, maxVisibleLines))
            if clamped != maxVisibleLines {
                maxVisibleLines = clamped
                return
            }
            save(clamped, key: Keys.maxVisibleLines)
        }
    }

    @Published var clickThrough: Bool {
        didSet { save(clickThrough, key: Keys.clickThrough) }
    }

    @Published var hideFromScreenShare: Bool {
        didSet { save(hideFromScreenShare, key: Keys.hideFromScreenShare) }
    }

    @Published var autoHideWhenSilent: Bool {
        didSet { save(autoHideWhenSilent, key: Keys.autoHideWhenSilent) }
    }

    @Published var autoHideDelaySec: Double {
        didSet {
            let clamped = max(1.0, min(12.0, autoHideDelaySec))
            if clamped != autoHideDelaySec {
                autoHideDelaySec = clamped
                return
            }
            save(clamped, key: Keys.autoHideDelaySec)
        }
    }

    @Published var overlayFrame: CGRect? {
        didSet {
            guard !isRestoring else { return }
            if let frame = overlayFrame {
                let dict: [String: Double] = [
                    "x": frame.origin.x,
                    "y": frame.origin.y,
                    "w": frame.size.width,
                    "h": frame.size.height,
                ]
                defaults.set(dict, forKey: Keys.overlayFrame)
            } else {
                defaults.removeObject(forKey: Keys.overlayFrame)
            }
        }
    }

    // MARK: - Audio / Capture Properties

    @Published var libraryModeMuteOutput: Bool {
        didSet { save(libraryModeMuteOutput, key: Keys.libraryModeMuteOutput) }
    }

    @Published var mixMicrophone: Bool {
        didSet { save(mixMicrophone, key: Keys.mixMicrophone) }
    }

    @Published var selectedSourceType: String {
        didSet { save(selectedSourceType, key: Keys.selectedSourceType) }
    }

    @Published var selectedAppBundleID: String {
        didSet { save(selectedAppBundleID, key: Keys.selectedAppBundleID) }
    }

    @Published var selectedAppName: String {
        didSet { save(selectedAppName, key: Keys.selectedAppName) }
    }

    // MARK: - Translation / ASR Properties

    @Published var sourceLang: String {
        didSet { save(sourceLang, key: Keys.sourceLang) }
    }

    @Published var domainPreset: String {
        didSet { save(domainPreset, key: Keys.domainPreset) }
    }

    @Published var asrModel: String {
        didSet { save(asrModel, key: Keys.asrModel) }
    }

    @Published var localModel: String {
        didSet { save(localModel, key: Keys.localModel) }
    }

    @Published var engine: String {
        didSet { save(engine, key: Keys.engine) }
    }

    @Published var geminiModel: String {
        didSet { save(geminiModel, key: Keys.geminiModel) }
    }

    /// In-memory only — intentionally never persisted to UserDefaults.
    @Published var geminiApiKey: String = ""

    @Published var clauseRefinement: Bool {
        didSet { save(clauseRefinement, key: Keys.clauseRefinement) }
    }

    @Published var pauseSec: Double {
        didSet {
            let clamped = max(0.20, min(2.0, pauseSec))
            if clamped != pauseSec {
                pauseSec = clamped
                return
            }
            save(clamped, key: Keys.pauseSec)
        }
    }

    @Published var maxChunkSec: Double {
        didSet {
            let clamped = max(2.5, min(15.0, maxChunkSec))
            if clamped != maxChunkSec {
                maxChunkSec = clamped
                return
            }
            save(clamped, key: Keys.maxChunkSec)
        }
    }

    @Published var serverPort: Int {
        didSet {
            let clamped = max(1024, min(65535, serverPort))
            if clamped != serverPort {
                serverPort = clamped
                return
            }
            save(clamped, key: Keys.serverPort)
        }
    }

    // MARK: - Init

    init(defaults: UserDefaults = UserDefaults(suiteName: AppPreferences.suiteName) ?? .standard) {
        self.defaults = defaults
        self.isRestoring = true

        self.fontFamily = defaults.string(forKey: Keys.fontFamily) ?? "PingFang TC"
        self.fontSize = defaults.object(forKey: Keys.fontSize) as? Double ?? 28.0
        if let rawWeight = defaults.string(forKey: Keys.fontWeight),
           let parsedWeight = SubtitleFontWeight(rawValue: rawWeight) {
            self.fontWeight = parsedWeight
        } else {
            self.fontWeight = .bold
        }
        self.zhColorHex = defaults.string(forKey: Keys.zhColorHex) ?? "#FFFFFF"
        self.srcColorHex = defaults.string(forKey: Keys.srcColorHex) ?? "#E2E8F0"
        self.outlineColorHex = defaults.string(forKey: Keys.outlineColorHex) ?? "#000000"
        self.outlineWidth = defaults.object(forKey: Keys.outlineWidth) as? Double ?? 3.0
        self.backgroundColorHex = defaults.string(forKey: Keys.backgroundColorHex) ?? "#0B0E14"
        self.backgroundOpacity = defaults.object(forKey: Keys.backgroundOpacity) as? Double ?? 0.0
        self.showSourceText = defaults.object(forKey: Keys.showSourceText) as? Bool ?? true
        self.maxVisibleLines = defaults.object(forKey: Keys.maxVisibleLines) as? Int ?? 2
        self.clickThrough = defaults.object(forKey: Keys.clickThrough) as? Bool ?? false
        self.hideFromScreenShare = defaults.object(forKey: Keys.hideFromScreenShare) as? Bool ?? true
        self.autoHideWhenSilent = defaults.object(forKey: Keys.autoHideWhenSilent) as? Bool ?? true
        let savedAutoHideDelay = defaults.object(forKey: Keys.autoHideDelaySec) as? Double ?? 3.5
        self.autoHideDelaySec = max(1.0, min(12.0, savedAutoHideDelay))

        if let dict = defaults.dictionary(forKey: Keys.overlayFrame),
           let x = dict["x"] as? Double,
           let y = dict["y"] as? Double,
           let w = dict["w"] as? Double,
           let h = dict["h"] as? Double,
           w >= 280, h >= 80 {
            self.overlayFrame = CGRect(x: x, y: y, width: w, height: h)
        } else {
            self.overlayFrame = nil
        }

        self.libraryModeMuteOutput = defaults.object(forKey: Keys.libraryModeMuteOutput) as? Bool ?? false
        self.mixMicrophone = defaults.object(forKey: Keys.mixMicrophone) as? Bool ?? false
        self.selectedSourceType = defaults.string(forKey: Keys.selectedSourceType) ?? "systemAll"
        self.selectedAppBundleID = defaults.string(forKey: Keys.selectedAppBundleID) ?? ""
        self.selectedAppName = defaults.string(forKey: Keys.selectedAppName) ?? ""

        self.sourceLang = defaults.string(forKey: Keys.sourceLang) ?? "ja"
        self.domainPreset = defaults.string(forKey: Keys.domainPreset) ?? "casual"
        self.asrModel = defaults.string(forKey: Keys.asrModel) ?? "mlx-community/cohere-transcribe-2.0-nano-8bit"
        self.localModel = defaults.string(forKey: Keys.localModel) ?? "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        let savedEngine = defaults.string(forKey: Keys.engine) ?? "local"
        self.engine = (savedEngine == "local" || savedEngine == "gemini") ? savedEngine : "local"
        self.geminiModel = defaults.string(forKey: Keys.geminiModel) ?? "gemini-2.5-flash"
        self.clauseRefinement = defaults.object(forKey: Keys.clauseRefinement) as? Bool ?? true
        self.pauseSec = defaults.object(forKey: Keys.pauseSec) as? Double ?? 0.50
        self.maxChunkSec = defaults.object(forKey: Keys.maxChunkSec) as? Double ?? 6.0
        self.serverPort = defaults.object(forKey: Keys.serverPort) as? Int ?? 8765

        self.isRestoring = false
    }

    // MARK: - Helpers

    private func save(_ value: Any?, key: String) {
        guard !isRestoring else { return }
        if let value {
            defaults.set(value, forKey: key)
        } else {
            defaults.removeObject(forKey: key)
        }
    }

    var availableFontFamilies: [String] {
        let system = NSFontManager.shared.availableFontFamilies
        let systemSet = Set(system)
        var ordered = Self.curatedFontFamilies.filter { systemSet.contains($0) }
        let curatedSet = Set(ordered)
        let remaining = system.filter { !curatedSet.contains($0) }.sorted()
        ordered.append(contentsOf: remaining)
        if !ordered.contains(fontFamily) {
            ordered.insert(fontFamily, at: 0)
        }
        return ordered
    }

    var audioSourceSelection: AudioSourceSelection {
        get {
            switch selectedSourceType {
            case "app":
                if !selectedAppBundleID.isEmpty {
                    return .app(
                        bundleID: selectedAppBundleID,
                        name: selectedAppName.isEmpty ? selectedAppBundleID : selectedAppName
                    )
                }
                return .systemAll
            case "microphone":
                return .microphone
            default:
                return .systemAll
            }
        }
        set {
            switch newValue {
            case .systemAll:
                selectedSourceType = "systemAll"
            case .app(let bundleID, let name):
                selectedSourceType = "app"
                selectedAppBundleID = bundleID
                selectedAppName = name
            case .microphone:
                selectedSourceType = "microphone"
            }
        }
    }

    var currentOpacityPreset: SubtitleOpacityPreset {
        if backgroundOpacity < 0.12 {
            return .clear
        } else if backgroundOpacity < 0.55 {
            return .tint
        } else {
            return .dark
        }
    }

    func applyOpacityPreset(_ preset: SubtitleOpacityPreset) {
        backgroundOpacity = preset.defaultOpacity
        if preset == .dark {
            backgroundColorHex = preset.defaultBackgroundColorHex
        } else if preset == .tint && backgroundColorHex.isEmpty {
            backgroundColorHex = preset.defaultBackgroundColorHex
        }
    }

    func applyDomainPreset(_ presetID: String, presets: [DomainPresetInfo] = ServerCatalogs.fallbackDomainPresets) {
        domainPreset = presetID
        if let preset = presets.first(where: { $0.id == presetID }) {
            pauseSec = preset.pauseSec
            maxChunkSec = preset.maxChunkSec
            clauseRefinement = preset.clauseRefinement
        }
    }

    func resetSubtitleStyleDefaults() {
        fontFamily = "PingFang TC"
        fontSize = 28.0
        fontWeight = .bold
        zhColorHex = "#FFFFFF"
        srcColorHex = "#E2E8F0"
        outlineColorHex = "#000000"
        outlineWidth = 3.0
        backgroundColorHex = "#0B0E14"
        backgroundOpacity = 0.0
        showSourceText = true
        maxVisibleLines = 2
        clickThrough = false
        hideFromScreenShare = true
        autoHideWhenSilent = true
        autoHideDelaySec = 3.5
        overlayFrame = nil
    }
}
