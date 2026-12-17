import AppKit
import Carbon
import Combine
import Foundation

// MARK: - Carbon Global Hotkey Manager

@MainActor
final class HotKeyManager {
    enum Action: UInt32, CaseIterable {
        case toggleCapture = 1
        case toggleClickThrough = 2
        case toggleOverlay = 3
        case openWindow = 4

        var keyCode: UInt32 {
            switch self {
            case .toggleCapture: return UInt32(kVK_ANSI_T)
            case .toggleClickThrough: return UInt32(kVK_ANSI_L)
            case .toggleOverlay: return UInt32(kVK_ANSI_H)
            case .openWindow: return UInt32(kVK_ANSI_O)
            }
        }

        var modifiers: UInt32 {
            UInt32(optionKey | cmdKey)
        }
    }

    var onAction: ((Action) -> Void)?

    private var eventHandlerRef: EventHandlerRef?
    private var hotKeyRefs: [EventHotKeyRef?] = []

    func registerAll() {
        unregisterAll()

        var eventSpec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let callback: EventHandlerUPP = { _, eventRef, userData in
            guard let eventRef, let userData else { return noErr }
            var hotKeyID = EventHotKeyID()
            let err = GetEventParameter(
                eventRef,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hotKeyID
            )
            guard err == noErr else { return err }
            let rawAction = hotKeyID.id
            let manager = Unmanaged<HotKeyManager>.fromOpaque(userData).takeUnretainedValue()
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    if let action = Action(rawValue: rawAction) {
                        manager.onAction?(action)
                    }
                }
            }
            return noErr
        }

        InstallEventHandler(
            GetApplicationEventTarget(),
            callback,
            1,
            &eventSpec,
            selfPtr,
            &eventHandlerRef
        )

        let signature: OSType = 0x4C54_484B // 'LTHK'
        for action in Action.allCases {
            var ref: EventHotKeyRef?
            let hkID = EventHotKeyID(signature: signature, id: action.rawValue)
            RegisterEventHotKey(
                action.keyCode,
                action.modifiers,
                hkID,
                GetApplicationEventTarget(),
                0,
                &ref
            )
            hotKeyRefs.append(ref)
        }
    }

    func unregisterAll() {
        for ref in hotKeyRefs {
            if let ref {
                UnregisterEventHotKey(ref)
            }
        }
        hotKeyRefs.removeAll()

        if let handler = eventHandlerRef {
            RemoveEventHandler(handler)
            eventHandlerRef = nil
        }
    }

    deinit {
        for ref in hotKeyRefs {
            if let ref {
                UnregisterEventHotKey(ref)
            }
        }
        if let handler = eventHandlerRef {
            RemoveEventHandler(handler)
        }
    }
}

// MARK: - Menu Bar Controller

@MainActor
final class MenuBarController: NSObject, NSMenuDelegate {
    private let coordinator: AppCoordinator
    private let windowController: TranscriptWindowController
    private let statusItem: NSStatusItem
    private let menu = NSMenu()
    private var cancellables: Set<AnyCancellable> = []

    init(coordinator: AppCoordinator, windowController: TranscriptWindowController) {
        self.coordinator = coordinator
        self.windowController = windowController
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()

        menu.delegate = self
        statusItem.menu = menu
        updateStatusIcon(isCapturing: coordinator.captureEngine.isCapturing)

        coordinator.captureEngine.$isCapturing
            .receive(on: DispatchQueue.main)
            .sink { [weak self] capturing in
                self?.updateStatusIcon(isCapturing: capturing)
            }
            .store(in: &cancellables)
    }

    private func updateStatusIcon(isCapturing: Bool) {
        guard let button = statusItem.button else { return }
        let symbolName = isCapturing ? "captions.bubble.fill" : "captions.bubble"
        let image = NSImage(systemSymbolName: symbolName, accessibilityDescription: "ZhCaption")
        image?.isTemplate = true
        button.image = image
        button.toolTip = isCapturing ? "ZhCaption (Capturing)" : "ZhCaption"
    }

    // MARK: - NSMenuDelegate

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()

        let prefs = coordinator.preferences
        let client = coordinator.client
        let capture = coordinator.captureEngine
        let overlay = coordinator.overlayController

        // Status header
        let statusText: String
        switch coordinator.serverSupervisor.state {
        case .starting:
            statusText = "Status: Starting backend…"
        case .error:
            statusText = "Status: Backend error"
        case .running:
            let msg = client.serverStatus?.message ?? client.connectionState.label
            statusText = "Status: \(msg)"
        }
        let headerItem = NSMenuItem(title: statusText, action: nil, keyEquivalent: "")
        headerItem.isEnabled = false
        menu.addItem(headerItem)

        let sourceHeader = NSMenuItem(
            title: "Source: \(prefs.audioSourceSelection.displayTitle)\(capture.isCapturing ? " (Live)" : "")",
            action: nil,
            keyEquivalent: ""
        )
        sourceHeader.isEnabled = false
        menu.addItem(sourceHeader)

        menu.addItem(.separator())

        // Start/Stop Capture (⌥⌘T)
        let captureItem = NSMenuItem(
            title: capture.isCapturing ? "Stop Capture" : "Start Capture",
            action: #selector(handleToggleCapture),
            keyEquivalent: "t"
        )
        captureItem.keyEquivalentModifierMask = [.option, .command]
        captureItem.target = self
        menu.addItem(captureItem)

        // Audio Source submenu
        let audioItem = NSMenuItem(title: "Audio Source", action: nil, keyEquivalent: "")
        audioItem.submenu = buildAudioSourceSubmenu()
        menu.addItem(audioItem)

        // Library Mode toggle
        let libraryItem = NSMenuItem(
            title: "Library Mode (Mute App)",
            action: #selector(handleToggleLibraryMode),
            keyEquivalent: ""
        )
        libraryItem.target = self
        libraryItem.state = prefs.libraryModeMuteOutput ? .on : .off
        menu.addItem(libraryItem)

        menu.addItem(.separator())

        // Overlay controls
        let overlayToggle = NSMenuItem(
            title: overlay.isVisible ? "Hide Subtitle Overlay" : "Show Subtitle Overlay",
            action: #selector(handleToggleOverlay),
            keyEquivalent: "h"
        )
        overlayToggle.keyEquivalentModifierMask = [.option, .command]
        overlayToggle.target = self
        menu.addItem(overlayToggle)

        let clickThroughItem = NSMenuItem(
            title: "Click-Through Overlay",
            action: #selector(handleToggleClickThrough),
            keyEquivalent: "l"
        )
        clickThroughItem.keyEquivalentModifierMask = [.option, .command]
        clickThroughItem.target = self
        clickThroughItem.state = prefs.clickThrough ? .on : .off
        menu.addItem(clickThroughItem)

        let screenShareItem = NSMenuItem(
            title: "Hide from Screen Share",
            action: #selector(handleToggleScreenShare),
            keyEquivalent: ""
        )
        screenShareItem.target = self
        screenShareItem.state = prefs.hideFromScreenShare ? .on : .off
        menu.addItem(screenShareItem)

        menu.addItem(.separator())

        // Source Language submenu
        let langItem = NSMenuItem(title: "Source Language", action: nil, keyEquivalent: "")
        langItem.submenu = buildSourceLanguageSubmenu()
        menu.addItem(langItem)

        // Domain Preset submenu
        let domainItem = NSMenuItem(title: "Domain Preset", action: nil, keyEquivalent: "")
        domainItem.submenu = buildDomainPresetSubmenu()
        menu.addItem(domainItem)

        // Subtitle Style submenu
        let styleItem = NSMenuItem(title: "Subtitle Style", action: nil, keyEquivalent: "")
        styleItem.submenu = buildSubtitleStyleSubmenu()
        menu.addItem(styleItem)

        menu.addItem(.separator())

        // Windows & Actions
        let openWinItem = NSMenuItem(
            title: "Open Transcript & Settings…",
            action: #selector(handleOpenWindow),
            keyEquivalent: "o"
        )
        openWinItem.keyEquivalentModifierMask = [.option, .command]
        openWinItem.target = self
        menu.addItem(openWinItem)

        let openWebItem = NSMenuItem(
            title: "Open Chrome Web UI",
            action: #selector(handleOpenWebUI),
            keyEquivalent: ""
        )
        openWebItem.target = self
        menu.addItem(openWebItem)

        let clearItem = NSMenuItem(
            title: "Clear Transcript",
            action: #selector(handleClear),
            keyEquivalent: ""
        )
        clearItem.target = self
        menu.addItem(clearItem)

        let resetItem = NSMenuItem(
            title: "Reset & Unload LLM",
            action: #selector(handleResetUnload),
            keyEquivalent: ""
        )
        resetItem.target = self
        menu.addItem(resetItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(
            title: "Quit ZhCaption",
            action: #selector(handleQuit),
            keyEquivalent: "q"
        )
        quitItem.target = self
        menu.addItem(quitItem)
    }

    // MARK: - Submenu Builders

    private func buildAudioSourceSubmenu() -> NSMenu {
        let sub = NSMenu()
        let prefs = coordinator.preferences
        let processes = coordinator.captureEngine.refreshProcesses()

        let sysItem = NSMenuItem(
            title: "System Audio (All Apps)",
            action: #selector(handleSelectSystemAudio),
            keyEquivalent: ""
        )
        sysItem.target = self
        if case .systemAll = prefs.audioSourceSelection {
            sysItem.state = .on
        }
        sub.addItem(sysItem)

        sub.addItem(.separator())

        if processes.isEmpty {
            let noneItem = NSMenuItem(title: "No audio apps detected", action: nil, keyEquivalent: "")
            noneItem.isEnabled = false
            sub.addItem(noneItem)
        } else {
            for proc in processes {
                let prefix = proc.isRunningOutput ? "● " : ""
                let item = NSMenuItem(
                    title: "\(prefix)\(proc.name)",
                    action: #selector(handleSelectAppAudio(_:)),
                    keyEquivalent: ""
                )
                item.target = self
                item.representedObject = proc
                if let icon = proc.icon?.copy() as? NSImage {
                    icon.size = NSSize(width: 16, height: 16)
                    item.image = icon
                }
                if case .app(let bid, _) = prefs.audioSourceSelection, bid == proc.bundleID {
                    item.state = .on
                }
                sub.addItem(item)
            }
        }

        sub.addItem(.separator())

        let micItem = NSMenuItem(
            title: "Microphone",
            action: #selector(handleSelectMicrophone),
            keyEquivalent: ""
        )
        micItem.target = self
        if case .microphone = prefs.audioSourceSelection {
            micItem.state = .on
        }
        sub.addItem(micItem)

        sub.addItem(.separator())

        let mixItem = NSMenuItem(
            title: "Mix Microphone",
            action: #selector(handleToggleMixMic),
            keyEquivalent: ""
        )
        mixItem.target = self
        mixItem.state = prefs.mixMicrophone ? .on : .off
        sub.addItem(mixItem)

        return sub
    }

    private func buildSourceLanguageSubmenu() -> NSMenu {
        let sub = NSMenu()
        let prefs = coordinator.preferences
        for lang in coordinator.client.sourceLanguages {
            let item = NSMenuItem(
                title: "\(lang.shortLabel) — \(lang.label)",
                action: #selector(handleSelectSourceLanguage(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = lang.code
            item.state = (prefs.sourceLang == lang.code) ? .on : .off
            sub.addItem(item)
        }
        return sub
    }

    private func buildDomainPresetSubmenu() -> NSMenu {
        let sub = NSMenu()
        let prefs = coordinator.preferences
        for preset in coordinator.client.domainPresets {
            let item = NSMenuItem(
                title: preset.label,
                action: #selector(handleSelectDomainPreset(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = preset.id
            item.state = (prefs.domainPreset == preset.id) ? .on : .off
            sub.addItem(item)
        }
        return sub
    }

    private func buildSubtitleStyleSubmenu() -> NSMenu {
        let sub = NSMenu()
        let prefs = coordinator.preferences

        for preset in SubtitleOpacityPreset.allCases {
            let item = NSMenuItem(
                title: "Backdrop: \(preset.buttonTitle)",
                action: #selector(handleSelectOpacityPreset(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = preset.rawValue
            item.state = (prefs.currentOpacityPreset == preset) ? .on : .off
            sub.addItem(item)
        }

        sub.addItem(.separator())

        let sizePresets: [(String, Double)] = [
            ("Size: Small (22pt)", 22),
            ("Size: Medium (28pt)", 28),
            ("Size: Large (36pt)", 36),
            ("Size: Extra Large (44pt)", 44),
        ]
        for (title, pts) in sizePresets {
            let item = NSMenuItem(
                title: title,
                action: #selector(handleSelectSizePreset(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = pts
            item.state = (abs(prefs.fontSize - pts) < 0.5) ? .on : .off
            sub.addItem(item)
        }

        sub.addItem(.separator())

        let customizeItem = NSMenuItem(
            title: "Customize…",
            action: #selector(handleOpenStyleCustomize),
            keyEquivalent: ""
        )
        customizeItem.target = self
        sub.addItem(customizeItem)

        return sub
    }

    // MARK: - Actions

    @objc private func handleToggleCapture() {
        coordinator.toggleCapture()
    }

    @objc private func handleSelectSystemAudio() {
        coordinator.selectAudioSource(.systemAll)
    }

    @objc private func handleSelectAppAudio(_ sender: NSMenuItem) {
        guard let proc = sender.representedObject as? AudioProcessInfo else { return }
        coordinator.selectAudioSource(.app(bundleID: proc.bundleID, name: proc.name))
    }

    @objc private func handleSelectMicrophone() {
        coordinator.selectAudioSource(.microphone)
    }

    @objc private func handleToggleMixMic() {
        coordinator.setMixMicrophone(!coordinator.preferences.mixMicrophone)
    }

    @objc private func handleToggleLibraryMode() {
        coordinator.setLibraryMode(!coordinator.preferences.libraryModeMuteOutput)
    }

    @objc private func handleToggleOverlay() {
        coordinator.overlayController.toggle()
    }

    @objc private func handleToggleClickThrough() {
        coordinator.preferences.clickThrough.toggle()
    }

    @objc private func handleToggleScreenShare() {
        coordinator.preferences.hideFromScreenShare.toggle()
    }

    @objc private func handleSelectSourceLanguage(_ sender: NSMenuItem) {
        guard let code = sender.representedObject as? String else { return }
        coordinator.preferences.sourceLang = code
    }

    @objc private func handleSelectDomainPreset(_ sender: NSMenuItem) {
        guard let presetId = sender.representedObject as? String else { return }
        coordinator.preferences.applyDomainPreset(presetId, presets: coordinator.client.domainPresets)
    }

    @objc private func handleSelectOpacityPreset(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let preset = SubtitleOpacityPreset(rawValue: raw)
        else { return }
        coordinator.preferences.applyOpacityPreset(preset)
    }

    @objc private func handleSelectSizePreset(_ sender: NSMenuItem) {
        guard let pts = sender.representedObject as? Double else { return }
        coordinator.preferences.fontSize = pts
    }

    @objc private func handleOpenStyleCustomize() {
        windowController.show(tab: .style)
    }

    @objc private func handleOpenWindow() {
        windowController.show()
    }

    @objc private func handleOpenWebUI() {
        coordinator.openWebUI()
    }

    @objc private func handleClear() {
        coordinator.client.clear()
    }

    @objc private func handleResetUnload() {
        coordinator.stopCapture(unload: true)
        coordinator.client.reset()
    }

    @objc private func handleQuit() {
        NSApp.terminate(nil)
    }
}
