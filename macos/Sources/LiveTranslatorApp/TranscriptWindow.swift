import AppKit
import Combine
import Foundation
import SwiftUI
import UniformTypeIdentifiers

enum TranscriptTab: String, CaseIterable, Identifiable {
    case transcript = "Transcript"
    case style = "Subtitle Style"
    case models = "Models & Language"

    var id: String { rawValue }
}

@MainActor
final class AppCoordinator: ObservableObject {
    let preferences: AppPreferences
    let serverSupervisor: ServerSupervisor
    let captureEngine: CoreAudioCaptureEngine
    let client: LiveTranslatorClient
    let overlayController: SubtitleOverlayController

    @Published var selectedTab: TranscriptTab = .transcript
    @Published var autoScroll: Bool = true
    @Published var uiAlertMessage: String?

    private var configSyncCancellable: AnyCancellable?

    init(
        preferences: AppPreferences,
        serverSupervisor: ServerSupervisor,
        captureEngine: CoreAudioCaptureEngine,
        client: LiveTranslatorClient,
        overlayController: SubtitleOverlayController
    ) {
        self.preferences = preferences
        self.serverSupervisor = serverSupervisor
        self.captureEngine = captureEngine
        self.client = client
        self.overlayController = overlayController

        self.captureEngine.onAudioFrame = { [weak self] data in
            self?.client.sendAudioFrame(data)
        }

        // Sync translation/ASR config changes to backend when connected.
        self.configSyncCancellable = preferences.objectWillChange
            .debounce(for: .milliseconds(120), scheduler: DispatchQueue.main)
            .sink { [weak self] _ in
                guard let self else { return }
                if self.client.connectionState == .connected {
                    self.client.sendConfig(self.preferences)
                }
            }
    }

    func toggleCapture() {
        if captureEngine.isCapturing {
            stopCapture()
        } else {
            startCapture()
        }
    }

    func startCapture() {
        uiAlertMessage = nil
        if client.connectionState == .disconnected {
            client.connect(port: preferences.serverPort, preferences: preferences)
        }
        client.sendConfig(preferences)
        if preferences.engine == "local" {
            client.warmupLLM()
        }

        do {
            try captureEngine.start(
                source: preferences.audioSourceSelection,
                libraryMode: preferences.libraryModeMuteOutput,
                mixMic: preferences.mixMicrophone
            )
            if !overlayController.isVisible {
                overlayController.show()
            }
        } catch {
            uiAlertMessage = error.localizedDescription
        }
    }

    func stopCapture(unload: Bool = false) {
        if captureEngine.isCapturing {
            captureEngine.stop()
            client.flush()
        }
        client.stop(unload: unload)
    }

    func selectAudioSource(_ selection: AudioSourceSelection) {
        preferences.audioSourceSelection = selection
        if captureEngine.isCapturing {
            startCapture()
        }
    }

    func setLibraryMode(_ enabled: Bool) {
        preferences.libraryModeMuteOutput = enabled
        captureEngine.setLibraryMode(enabled)
    }

    func setMixMicrophone(_ enabled: Bool) {
        preferences.mixMicrophone = enabled
        captureEngine.setMixMicrophone(enabled)
    }

    func openWebUI() {
        if let url = URL(string: "http://127.0.0.1:\(preferences.serverPort)") {
            NSWorkspace.shared.open(url)
        }
    }

    func openServerLog() {
        NSWorkspace.shared.open(serverSupervisor.logFileURL)
    }
}

// MARK: - Window Controller

@MainActor
final class TranscriptWindowController: NSObject, NSWindowDelegate {
    private let coordinator: AppCoordinator
    private var window: NSWindow?
    private var isTerminating = false

    init(coordinator: AppCoordinator) {
        self.coordinator = coordinator
        super.init()
    }

    func show(tab: TranscriptTab? = nil) {
        if let tab {
            coordinator.selectedTab = tab
        }
        if window == nil {
            let rootView = TranscriptRootView(coordinator: coordinator)
            let hosting = NSHostingController(rootView: rootView)
            let win = NSWindow(contentViewController: hosting)
            win.title = "ZhCaption"
            win.setContentSize(NSSize(width: 920, height: 660))
            win.minSize = NSSize(width: 760, height: 560)
            win.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            win.center()
            win.isReleasedWhenClosed = false
            win.delegate = self
            self.window = win
        }

        NSApp.setActivationPolicy(.regular)
        applyCustomDockIcon()
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func closeForTermination() {
        isTerminating = true
        window?.orderOut(nil)
        window?.close()
    }

    func windowWillClose(_ notification: Notification) {
        guard !isTerminating else { return }
        isTerminating = true
        NSApp.terminate(nil)
    }
}

// MARK: - Live Subtitle Preview (AppKit-backed for 1:1 Fidelity)

private final class SubtitlePreviewNSView: NSView {
    unowned let preferences: AppPreferences
    var sampleSrc: String = "今日はとてもいい天気ですね。"
    var sampleZh: String = "今天天氣真好呢。"
    var samplePastSrc: String = "おはようございます。"
    var samplePastZh: String = "早安。"

    init(preferences: AppPreferences) {
        self.preferences = preferences
        super.init(frame: .zero)
        wantsLayer = true
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)

        // Film-like backdrop gradient + subtle grid so Clear/Tint/Dark & outline stand out clearly
        let bgGrad = NSGradient(colors: [
            NSColor(calibratedRed: 0.14, green: 0.19, blue: 0.28, alpha: 1.0),
            NSColor(calibratedRed: 0.25, green: 0.22, blue: 0.30, alpha: 1.0),
            NSColor(calibratedRed: 0.11, green: 0.15, blue: 0.22, alpha: 1.0),
        ])
        bgGrad?.draw(in: bounds, angle: 28)

        let overlayRect = bounds.insetBy(dx: 16, dy: 12)
        NSGraphicsContext.saveGraphicsState()
        let clipPath = NSBezierPath(roundedRect: overlayRect, xRadius: 12, yRadius: 12)
        clipPath.addClip()

        let lines: [OverlaySubtitleLine] = [
            OverlaySubtitleLine(zh: samplePastZh, src: samplePastSrc, state: .past),
            OverlaySubtitleLine(zh: sampleZh, src: sampleSrc, state: .current),
        ]
        SubtitleDrawing.drawSubtitles(in: overlayRect, lines: lines, preferences: preferences)
        NSGraphicsContext.restoreGraphicsState()

        NSColor.white.withAlphaComponent(0.18).setStroke()
        clipPath.lineWidth = 1.0
        clipPath.stroke()
    }
}

private struct SubtitlePreviewBox: NSViewRepresentable {
    @ObservedObject var preferences: AppPreferences

    func makeNSView(context: Context) -> SubtitlePreviewNSView {
        SubtitlePreviewNSView(preferences: preferences)
    }

    func updateNSView(_ nsView: SubtitlePreviewNSView, context: Context) {
        nsView.needsDisplay = true
    }
}

// MARK: - Root SwiftUI View

struct TranscriptRootView: View {
    @ObservedObject var coordinator: AppCoordinator
    @ObservedObject var preferences: AppPreferences
    @ObservedObject var serverSupervisor: ServerSupervisor
    @ObservedObject var captureEngine: CoreAudioCaptureEngine
    @ObservedObject var client: LiveTranslatorClient
    @ObservedObject var overlayController: SubtitleOverlayController

    init(coordinator: AppCoordinator) {
        self.coordinator = coordinator
        self.preferences = coordinator.preferences
        self.serverSupervisor = coordinator.serverSupervisor
        self.captureEngine = coordinator.captureEngine
        self.client = coordinator.client
        self.overlayController = coordinator.overlayController
    }

    var body: some View {
        VStack(spacing: 0) {
            topControlBar
            Divider()

            Picker("", selection: $coordinator.selectedTab) {
                ForEach(TranscriptTab.allCases) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 16)
            .padding(.vertical, 10)

            Divider()

            Group {
                switch coordinator.selectedTab {
                case .transcript:
                    TranscriptTabView(coordinator: coordinator)
                case .style:
                    SubtitleStyleTabView(coordinator: coordinator)
                case .models:
                    ModelsLanguageTabView(coordinator: coordinator)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider()
            bottomTelemetryBar
        }
    }

    // MARK: - Top Control Bar

    private var topControlBar: some View {
        HStack(spacing: 12) {
            Button(action: { coordinator.toggleCapture() }) {
                Label(
                    captureEngine.isCapturing ? "Stop Capture" : "Start Capture",
                    systemImage: captureEngine.isCapturing ? "stop.circle.fill" : "record.circle"
                )
            }
            .buttonStyle(.borderedProminent)
            .tint(captureEngine.isCapturing ? .red : .accentColor)

            Menu {
                Button {
                    coordinator.selectAudioSource(.systemAll)
                } label: {
                    if case .systemAll = preferences.audioSourceSelection {
                        Label("System Audio (All Apps)", systemImage: "checkmark")
                    } else {
                        Text("System Audio (All Apps)")
                    }
                }

                Divider()

                if captureEngine.availableProcesses.isEmpty {
                    Text("No active audio apps detected")
                } else {
                    ForEach(captureEngine.availableProcesses) { proc in
                        Button {
                            coordinator.selectAudioSource(.app(bundleID: proc.bundleID, name: proc.name))
                        } label: {
                            let prefix = proc.isRunningOutput ? "● " : ""
                            if case .app(let bid, _) = preferences.audioSourceSelection, bid == proc.bundleID {
                                Label("\(prefix)\(proc.name)", systemImage: "checkmark")
                            } else {
                                Text("\(prefix)\(proc.name)")
                            }
                        }
                    }
                }

                Divider()

                Button {
                    coordinator.selectAudioSource(.microphone)
                } label: {
                    if case .microphone = preferences.audioSourceSelection {
                        Label("Microphone", systemImage: "checkmark")
                    } else {
                        Text("Microphone")
                    }
                }
            } label: {
                Label(preferences.audioSourceSelection.displayTitle, systemImage: "speaker.wave.2")
                    .lineLimit(1)
                    .frame(maxWidth: 210, alignment: .leading)
            }
            .onTapGesture {
                captureEngine.refreshProcesses()
            }

            // Live RMS meter
            ProgressView(value: min(1.0, Double(captureEngine.rmsLevel) * 6.0))
                .progressViewStyle(.linear)
                .frame(width: 56)
                .help("Live audio input level")

            Toggle("Mute App", isOn: Binding(
                get: { preferences.libraryModeMuteOutput },
                set: { coordinator.setLibraryMode($0) }
            ))
            .toggleStyle(.checkbox)
            .help("Library Mode: mute captured app's speaker output while still transcribing it")

            Spacer()

            Button {
                overlayController.toggle()
            } label: {
                Label(
                    overlayController.isVisible ? "Hide Overlay" : "Show Overlay",
                    systemImage: overlayController.isVisible ? "captions.bubble.fill" : "captions.bubble"
                )
            }

            Toggle("Click-Through", isOn: $preferences.clickThrough)
                .toggleStyle(.switch)
                .controlSize(.small)

            Button("Clear") {
                client.clear()
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(.bar)
    }

    // MARK: - Bottom Telemetry Bar

    private var bottomTelemetryBar: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let err = coordinator.uiAlertMessage ?? captureEngine.errorMessage ?? client.lastError {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(err)
                        .font(.caption)
                        .lineLimit(2)
                    Spacer()
                    Button("Dismiss") {
                        coordinator.uiAlertMessage = nil
                        client.lastError = nil
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                }
                .padding(.horizontal, 14)
                .padding(.top, 4)
            }

            HStack(spacing: 10) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(statusDotColor)
                        .frame(width: 8, height: 8)
                    Text(serverStatusLabel)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Text(client.telemetryPillText(preferences: preferences))
                    .font(.caption.monospacedDigit())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.12))
                    .foregroundStyle(.primary)
                    .clipShape(Capsule())
                    .overlay(
                        Capsule()
                            .strokeBorder(Color.accentColor.opacity(0.28), lineWidth: 0.75)
                    )
                    .lineLimit(1)

                if let status = client.serverStatus {
                    Text("ASR: \(status.effectiveAsrState) · LLM: \(status.effectiveLlmState)\(status.vadBackend.map { " · VAD: \($0)" } ?? "")")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer()

                if let mem = client.memoryStats {
                    Text(
                        String(
                            format: "RSS %.0f MB · MLX %.0f/%.0f MB · Dropped %d",
                            mem.processRssMb,
                            mem.mlxActiveMb,
                            mem.mlxPeakMb,
                            mem.droppedChunks
                        )
                    )
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
        }
        .background(.bar)
    }

    private var statusDotColor: Color {
        switch serverSupervisor.state {
        case .error: return .red
        case .starting: return .orange
        case .running:
            return client.connectionState == .connected ? .green : .yellow
        }
    }

    private var serverStatusLabel: String {
        switch serverSupervisor.state {
        case .starting: return "Backend starting…"
        case .error: return "Backend error"
        case .running:
            if let msg = client.serverStatus?.message, !msg.isEmpty {
                return msg
            }
            return client.connectionState.label
        }
    }
}

// MARK: - Tab 1: Transcript

private struct TranscriptTabView: View {
    @ObservedObject var coordinator: AppCoordinator
    @ObservedObject var client: LiveTranslatorClient

    init(coordinator: AppCoordinator) {
        self.coordinator = coordinator
        self.client = coordinator.client
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("\(client.transcripts.count) segments")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Toggle("Auto-scroll", isOn: $coordinator.autoScroll)
                    .toggleStyle(.checkbox)
                    .font(.caption)
                Button("Export .TXT") {
                    exportFile(content: client.exportTXT(), defaultName: "transcript.txt", ext: "txt")
                }
                .disabled(client.transcripts.isEmpty)
                Button("Export .SRT") {
                    exportFile(content: client.exportSRT(), defaultName: "subtitles.srt", ext: "srt")
                }
                .disabled(client.transcripts.isEmpty)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)

            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        if client.transcripts.isEmpty && client.interimSrc.isEmpty && client.interimZh.isEmpty {
                            VStack(spacing: 8) {
                                Image(systemName: "waveform")
                                    .font(.largeTitle)
                                    .foregroundStyle(.tertiary)
                                Text("Click Start Capture (⌥⌘T) or select an app from the menu bar.")
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.top, 80)
                        }

                        ForEach(client.transcripts) { entry in
                            TranscriptRowView(entry: entry)
                                .id(entry.id)
                        }

                        if !client.interimSrc.isEmpty || !client.interimZh.isEmpty {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("LIVE")
                                        .font(.caption2.bold())
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.blue.opacity(0.2))
                                        .foregroundStyle(.blue)
                                        .clipShape(Capsule())
                                    Spacer()
                                }
                                if !client.interimSrc.isEmpty {
                                    Text(client.interimSrc)
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                }
                                if !client.interimZh.isEmpty {
                                    Text(client.interimZh)
                                        .font(.title3.weight(.medium))
                                        .foregroundStyle(.primary)
                                }
                            }
                            .padding(12)
                            .background(Color.blue.opacity(0.06))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                            .id("live-interim")
                        }
                    }
                    .padding(16)
                }
                .onChange(of: client.transcripts.count) { _, _ in
                    guard coordinator.autoScroll else { return }
                    if let last = client.transcripts.last {
                        withAnimation(.easeOut(duration: 0.15)) {
                            proxy.scrollTo(last.id, anchor: .bottom)
                        }
                    }
                }
                .onChange(of: client.interimSrc) { _, _ in
                    guard coordinator.autoScroll, !client.interimSrc.isEmpty else { return }
                    withAnimation(.easeOut(duration: 0.12)) {
                        proxy.scrollTo("live-interim", anchor: .bottom)
                    }
                }
            }
        }
    }

    private func exportFile(content: String, defaultName: String, ext: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = defaultName
        panel.allowedContentTypes = [UTType(filenameExtension: ext) ?? .plainText]
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            try? content.write(to: url, atomically: true, encoding: .utf8)
        }
    }
}

private struct TranscriptRowView: View {
    let entry: TranscriptEntry

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text(formatTime(entry.elapsedSec))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)

                if entry.isProvisional {
                    Text("Provisional")
                        .font(.caption2)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.orange.opacity(0.18))
                        .foregroundStyle(.orange)
                        .clipShape(Capsule())
                }

                Spacer()

                if entry.asrMs > 0 || entry.mtMs > 0 {
                    Text("ASR \(entry.asrMs)ms · MT \(entry.mtMs)ms")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
            }

            if !entry.src.isEmpty {
                Text(entry.src)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }

            if !entry.zh.isEmpty {
                Text(entry.zh)
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(.primary)
                    .textSelection(.enabled)
            } else {
                Text("Translating…")
                    .font(.callout.italic())
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func formatTime(_ sec: Double) -> String {
        let total = max(0, Int(sec.rounded()))
        return String(format: "%02d:%02d", total / 60, total % 60)
    }
}

// MARK: - Tab 2: Subtitle Style

private struct SubtitleStyleTabView: View {
    @ObservedObject var coordinator: AppCoordinator
    @ObservedObject var preferences: AppPreferences

    init(coordinator: AppCoordinator) {
        self.coordinator = coordinator
        self.preferences = coordinator.preferences
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Live Overlay Preview")
                        .font(.headline)
                    SubtitlePreviewBox(preferences: preferences)
                        .frame(height: 155)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                }

                Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 14) {
                    GridRow {
                        GroupBox("Typography") {
                            VStack(alignment: .leading, spacing: 10) {
                                Picker("Font Family", selection: $preferences.fontFamily) {
                                    ForEach(preferences.availableFontFamilies, id: \.self) { fam in
                                        Text(fam).tag(fam)
                                    }
                                }

                                HStack {
                                    Text("Font Size: \(Int(preferences.fontSize)) pt")
                                    Slider(value: $preferences.fontSize, in: 16...56, step: 1)
                                }

                                Picker("Weight", selection: $preferences.fontWeight) {
                                    ForEach(SubtitleFontWeight.allCases) { w in
                                        Text(w.label).tag(w)
                                    }
                                }

                                Toggle("Show Original Source Text", isOn: $preferences.showSourceText)

                                Stepper("Visible Lines: \(preferences.maxVisibleLines)", value: $preferences.maxVisibleLines, in: 1...4)
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }

                        GroupBox("Colors & Outline") {
                            VStack(alignment: .leading, spacing: 10) {
                                colorRow("Translation Color", hex: $preferences.zhColorHex, fallback: .white)
                                colorRow("Source Text Color", hex: $preferences.srcColorHex, fallback: .gray)
                                colorRow("Outline Color", hex: $preferences.outlineColorHex, fallback: .black)

                                HStack {
                                    Text(String(format: "Outline Width: %.1f", preferences.outlineWidth))
                                    Slider(value: $preferences.outlineWidth, in: 0...6, step: 0.5)
                                }
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }

                    GridRow {
                        GroupBox("Backdrop & Window") {
                            VStack(alignment: .leading, spacing: 10) {
                                HStack {
                                    Text("Preset:")
                                    ForEach(SubtitleOpacityPreset.allCases) { preset in
                                        Button(preset.buttonTitle) {
                                            preferences.applyOpacityPreset(preset)
                                        }
                                        .buttonStyle(.bordered)
                                    }
                                }

                                colorRow("Background Color", hex: $preferences.backgroundColorHex, fallback: .black)

                                HStack {
                                    Text("Opacity: \(Int(round(preferences.backgroundOpacity * 100)))%")
                                    Slider(value: $preferences.backgroundOpacity, in: 0.0...0.95, step: 0.02)
                                }
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }

                        GroupBox("Behavior & Privacy") {
                            VStack(alignment: .leading, spacing: 10) {
                                Toggle("Click-Through (Lock Position)", isOn: $preferences.clickThrough)
                                Toggle("Hide Overlay from Screen Share", isOn: $preferences.hideFromScreenShare)
                                Toggle("Auto-Hide When Dialogue Ends", isOn: $preferences.autoHideWhenSilent)

                                if preferences.autoHideWhenSilent {
                                    HStack {
                                        Text("Auto-Hide Delay: \(String(format: "%.1f s", preferences.autoHideDelaySec))")
                                        Slider(value: $preferences.autoHideDelaySec, in: 1.0...12.0, step: 0.5)
                                    }
                                }

                                HStack(spacing: 10) {
                                    Button("Reset Position") {
                                        coordinator.overlayController.resetPosition()
                                    }
                                    Button("Reset Style Defaults") {
                                        preferences.resetSubtitleStyleDefaults()
                                    }
                                }
                                .padding(.top, 4)
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
            }
            .padding(16)
        }
    }

    private func colorRow(_ title: String, hex: Binding<String>, fallback: Color) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(hex.wrappedValue)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            ColorPicker("", selection: Binding(
                get: { Color(hex: hex.wrappedValue, fallback: fallback) },
                set: { hex.wrappedValue = $0.toHexString() }
            ), supportsOpacity: false)
            .labelsHidden()
        }
    }
}

// MARK: - Tab 3: Models & Language

private struct ModelsLanguageTabView: View {
    @ObservedObject var coordinator: AppCoordinator
    @ObservedObject var preferences: AppPreferences
    @ObservedObject var client: LiveTranslatorClient

    init(coordinator: AppCoordinator) {
        self.coordinator = coordinator
        self.preferences = coordinator.preferences
        self.client = coordinator.client
    }

    var body: some View {
        Form {
            Section("Language & Domain Preset") {
                Picker("Source Language", selection: $preferences.sourceLang) {
                    ForEach(client.sourceLanguages) { lang in
                        Text(lang.label).tag(lang.code)
                    }
                }

                Picker("Domain Preset", selection: Binding(
                    get: { preferences.domainPreset },
                    set: { preferences.applyDomainPreset($0, presets: client.domainPresets) }
                )) {
                    ForEach(client.domainPresets) { preset in
                        Text(preset.label).tag(preset.id)
                    }
                }

                if let activePreset = client.domainPresets.first(where: { $0.id == preferences.domainPreset }),
                   !activePreset.description.isEmpty {
                    Text(activePreset.description)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section("Speech Recognition (ASR)") {
                Picker("ASR Model", selection: $preferences.asrModel) {
                    ForEach(client.asrModels) { model in
                        Text(model.label).tag(model.id)
                    }
                }
            }

            Section("Translation Engine") {
                Picker("Engine", selection: $preferences.engine) {
                    Text("Local MLX LLM").tag("local")
                    Text("Gemini (Cloud)").tag("gemini")
                }

                if preferences.engine == "local" {
                    Picker("Local LLM", selection: $preferences.localModel) {
                        ForEach(client.localModels) { model in
                            Text(model.label).tag(model.id)
                        }
                    }
                }

                if preferences.engine == "gemini" {
                    Picker("Gemini Model", selection: $preferences.geminiModel) {
                        Text("gemini-2.5-flash").tag("gemini-2.5-flash")
                        Text("gemini-2.5-flash-lite").tag("gemini-2.5-flash-lite")
                    }

                    SecureField("Gemini API Key (in-memory only)", text: $preferences.geminiApiKey)
                }
            }

            Section("Segmentation & Refinement") {
                Toggle("Clause Refinement (Merge Incomplete Clauses)", isOn: $preferences.clauseRefinement)

                HStack {
                    Text(String(format: "Pause Threshold: %.2f s", preferences.pauseSec))
                    Slider(value: $preferences.pauseSec, in: 0.25...1.50, step: 0.05)
                }

                HStack {
                    Text(String(format: "Max Segment: %.1f s", preferences.maxChunkSec))
                    Slider(value: $preferences.maxChunkSec, in: 3.0...12.0, step: 0.5)
                }
            }

            Section("Backend & Diagnostics") {
                HStack {
                    Text("Server Port")
                    Spacer()
                    TextField("Port", value: $preferences.serverPort, format: .number)
                        .frame(width: 80)
                        .multilineTextAlignment(.trailing)
                    Button("Restart Backend") {
                        coordinator.serverSupervisor.restart(port: preferences.serverPort)
                        client.connect(port: preferences.serverPort, preferences: preferences)
                    }
                }

                if let projectDir = coordinator.serverSupervisor.projectDir {
                    LabeledContent("Project Directory") {
                        Text(projectDir.path)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                HStack(spacing: 12) {
                    Button("Reset & Unload LLM", role: .destructive) {
                        coordinator.stopCapture(unload: true)
                        client.reset()
                    }
                    Button("Open Server Log") {
                        coordinator.openServerLog()
                    }
                    Button("Open Web UI") {
                        coordinator.openWebUI()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }
}
