import Combine
import Foundation

// MARK: - Inbound WS JSON Envelope

private struct WSInboundEnvelope: Decodable {
    let type: String
    let id: Int?
    let replacesId: Int?
    let elapsedSec: Double?
    let ja: String?
    let src: String?
    let zh: String?
    let provisional: Bool?
    let asrMs: Int?
    let mtMs: Int?
    let sessionGen: Int?
    let clientEpoch: Int?
    let message: String?

    enum CodingKeys: String, CodingKey {
        case type
        case id
        case replacesId = "replaces_id"
        case elapsedSec = "elapsed_sec"
        case ja
        case src
        case zh
        case provisional
        case asrMs = "asr_ms"
        case mtMs = "mt_ms"
        case sessionGen = "session_gen"
        case clientEpoch = "client_epoch"
        case message
    }
}

@MainActor
final class LiveTranslatorClient: ObservableObject {
    enum ConnectionState: Equatable {
        case disconnected
        case connecting
        case connected

        var label: String {
            switch self {
            case .disconnected: return "Disconnected"
            case .connecting: return "Connecting…"
            case .connected: return "Connected"
            }
        }
    }

    @Published private(set) var connectionState: ConnectionState = .disconnected
    @Published private(set) var serverStatus: ServerStatus?
    @Published private(set) var memoryStats: MemoryStats?
    @Published private(set) var transcripts: [TranscriptEntry] = []
    @Published private(set) var interimSrc: String = ""
    @Published private(set) var interimZh: String = ""
    @Published private(set) var lastAsrMs: Int? = nil
    @Published private(set) var lastMtMs: Int? = nil
    @Published private(set) var isTranslatingMt: Bool = false
    @Published var lastError: String?

    @Published private(set) var asrModels: [ASRModelInfo] = ServerCatalogs.fallbackASRModels
    @Published private(set) var localModels: [LocalModelInfo] = ServerCatalogs.fallbackLocalModels
    @Published private(set) var sourceLanguages: [SourceLanguageInfo] = ServerCatalogs.fallbackSourceLanguages
    @Published private(set) var domainPresets: [DomainPresetInfo] = ServerCatalogs.fallbackDomainPresets

    private var webSocketTask: URLSessionWebSocketTask?
    private let session: URLSession
    private var receiveTask: Task<Void, Never>?
    private var reconnectTask: Task<Void, Never>?
    private var memoryPollTimer: Timer?

    private var activePort: Int = 8765
    private weak var boundPreferences: AppPreferences?
    private var shouldStayConnected: Bool = false
    private var reconnectAttempt: Int = 0

    // Epoch & session gating matching static/index.html + server.py
    private var clientEpoch: Int = 0
    private var pendingAckEpoch: Int = 0
    private var activeServerSessionGen: Int?

    init() {
        let cfg = URLSessionConfiguration.default
        cfg.waitsForConnectivity = false
        self.session = URLSession(configuration: cfg)
    }

    deinit {
        memoryPollTimer?.invalidate()
        receiveTask?.cancel()
        reconnectTask?.cancel()
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
    }

    // MARK: - Connection Lifecycle

    func connect(port: Int, preferences: AppPreferences) {
        activePort = port
        boundPreferences = preferences
        shouldStayConnected = true
        reconnectAttempt = 0

        startMemoryPolling()
        openWebSocket()
    }

    func disconnect() {
        shouldStayConnected = false
        reconnectTask?.cancel()
        reconnectTask = nil
        memoryPollTimer?.invalidate()
        memoryPollTimer = nil

        receiveTask?.cancel()
        receiveTask = nil
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        webSocketTask = nil
        connectionState = .disconnected
    }

    private func openWebSocket() {
        reconnectTask?.cancel()
        reconnectTask = nil
        receiveTask?.cancel()
        receiveTask = nil
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        webSocketTask = nil

        guard shouldStayConnected,
              let url = URL(string: "ws://127.0.0.1:\(activePort)/ws")
        else {
            connectionState = .disconnected
            return
        }

        connectionState = .connecting
        activeServerSessionGen = nil
        pendingAckEpoch = 0
        resetTelemetry()

        let task = session.webSocketTask(with: url)
        self.webSocketTask = task
        task.resume()

        receiveTask = Task { [weak self] in
            guard let self else { return }
            await self.runReceiveLoop(for: task)
        }

        // Send initial config right away; URLSessionWebSocketTask queues until handshake completes.
        if let prefs = boundPreferences {
            sendConfig(prefs)
        }
        Task { [weak self] in
            await self?.pollMemoryNow()
        }
    }

    private func runReceiveLoop(for task: URLSessionWebSocketTask) async {
        while !Task.isCancelled && webSocketTask === task {
            do {
                let message = try await task.receive()
                if connectionState != .connected {
                    connectionState = .connected
                    reconnectAttempt = 0
                    lastError = nil
                }
                switch message {
                case .string(let text):
                    handleInboundText(text)
                case .data(let data):
                    if let text = String(data: data, encoding: .utf8) {
                        handleInboundText(text)
                    }
                @unknown default:
                    break
                }
            } catch {
                if !Task.isCancelled && webSocketTask === task {
                    handleDisconnect(error: error)
                }
                break
            }
        }
    }

    private func handleDisconnect(error: Error) {
        webSocketTask = nil
        connectionState = .disconnected

        guard shouldStayConnected else { return }
        reconnectAttempt += 1
        let delaySec = min(3.0, Double(reconnectAttempt))
        reconnectTask?.cancel()
        reconnectTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(delaySec * 1_000_000_000))
            guard let self, !Task.isCancelled, self.shouldStayConnected else { return }
            self.openWebSocket()
        }
    }

    // MARK: - Outbound Commands

    func sendConfig(_ preferences: AppPreferences) {
        var payload: [String: Any] = [
            "type": "config",
            "engine": preferences.engine,
            "gemini_model": preferences.geminiModel,
            "gemini_api_key": preferences.geminiApiKey,
            "clause_refinement": preferences.clauseRefinement,
            "asr_model": preferences.asrModel,
            "local_model": preferences.localModel,
            "pause_sec": preferences.pauseSec,
            "max_chunk_sec": preferences.maxChunkSec,
            "source_lang": preferences.sourceLang,
            "domain_preset": preferences.domainPreset,
        ]
        if preferences.geminiApiKey.isEmpty {
            payload["gemini_api_key"] = ""
        }
        sendJSON(payload)
    }

    func sendAudioFrame(_ data: Data) {
        guard let task = webSocketTask, connectionState == .connected else { return }
        task.send(.data(data)) { _ in }
    }

    func flush() {
        sendJSON(["type": "flush"])
    }

    func warmupLLM() {
        sendJSON(["type": "warmup_llm"])
    }

    func clear() {
        clientEpoch += 1
        pendingAckEpoch = clientEpoch
        transcripts.removeAll()
        interimSrc = ""
        interimZh = ""
        resetTelemetry()
        lastError = nil
        sendJSON([
            "type": "clear",
            "client_epoch": clientEpoch,
        ])
    }

    func stop(unload: Bool = false) {
        clientEpoch += 1
        pendingAckEpoch = clientEpoch
        interimSrc = ""
        interimZh = ""
        resetTelemetry()
        sendJSON([
            "type": "stop",
            "unload": unload,
            "client_epoch": clientEpoch,
        ])
    }

    func reset() {
        clientEpoch += 1
        pendingAckEpoch = clientEpoch
        transcripts.removeAll()
        interimSrc = ""
        interimZh = ""
        resetTelemetry()
        lastError = nil
        sendJSON([
            "type": "reset",
            "client_epoch": clientEpoch,
        ])
    }

    private func resetTelemetry() {
        lastAsrMs = nil
        lastMtMs = nil
        isTranslatingMt = false
    }

    private func sendJSON(_ object: [String: Any]) {
        guard let task = webSocketTask,
              let data = try? JSONSerialization.data(withJSONObject: object),
              let text = String(data: data, encoding: .utf8)
        else {
            return
        }
        task.send(.string(text)) { [weak self] error in
            if let error {
                Task { @MainActor [weak self] in
                    self?.lastError = "WebSocket send error: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Inbound Message Handling

    private func shouldAcceptTranscriptMessage(sessionGen: Int?) -> Bool {
        if pendingAckEpoch > 0 {
            return false
        }
        if let sg = sessionGen {
            if let active = activeServerSessionGen, sg < active {
                return false
            }
            activeServerSessionGen = sg
        }
        return true
    }

    private func handleInboundText(_ text: String) {
        guard let data = text.data(using: .utf8) else { return }
        let decoder = JSONDecoder()

        guard let env = try? decoder.decode(WSInboundEnvelope.self, from: data) else {
            return
        }

        switch env.type {
        case "status":
            if let status = try? decoder.decode(ServerStatus.self, from: data) {
                serverStatus = status
                updateCatalogs(from: status)
            }
            connectionState = .connected
            reconnectAttempt = 0

        case "interim":
            guard shouldAcceptTranscriptMessage(sessionGen: env.sessionGen) else { return }
            interimSrc = env.src ?? env.ja ?? ""
            interimZh = env.zh ?? ""

        case "final_ja":
            guard shouldAcceptTranscriptMessage(sessionGen: env.sessionGen),
                  let segId = env.id
            else { return }
            let srcText = env.src ?? env.ja ?? ""
            let elapsed = env.elapsedSec ?? 0.0
            let asrMs = env.asrMs ?? 0
            if let asr = env.asrMs {
                lastAsrMs = max(0, asr)
            }
            isTranslatingMt = true

            if let replacesId = env.replacesId,
               let idx = transcripts.firstIndex(where: { $0.serverId == replacesId }) {
                let existing = transcripts[idx]
                transcripts[idx] = TranscriptEntry(
                    id: existing.id,
                    serverId: segId,
                    elapsedSec: elapsed,
                    src: srcText,
                    zh: existing.zh,
                    isProvisional: existing.isProvisional,
                    asrMs: asrMs,
                    mtMs: existing.mtMs,
                    timestamp: existing.timestamp
                )
            } else if let idx = transcripts.firstIndex(where: { $0.serverId == segId }) {
                transcripts[idx].src = srcText
                transcripts[idx].asrMs = asrMs
                transcripts[idx].elapsedSec = elapsed
            } else {
                transcripts.append(
                    TranscriptEntry(
                        serverId: segId,
                        elapsedSec: elapsed,
                        src: srcText,
                        zh: "",
                        isProvisional: false,
                        asrMs: asrMs,
                        mtMs: 0
                    )
                )
            }
            interimSrc = ""
            interimZh = ""

        case "final_delta":
            guard shouldAcceptTranscriptMessage(sessionGen: env.sessionGen),
                  let segId = env.id,
                  let zh = env.zh
            else { return }
            if let idx = transcripts.firstIndex(where: { $0.serverId == segId }) {
                transcripts[idx].zh = zh
            }

        case "final":
            guard shouldAcceptTranscriptMessage(sessionGen: env.sessionGen),
                  let segId = env.id
            else { return }
            let srcText = env.src ?? env.ja ?? ""
            let zhText = env.zh ?? ""
            let elapsed = env.elapsedSec ?? 0.0
            let provisional = env.provisional ?? false
            let asrMs = env.asrMs ?? 0
            let mtMs = env.mtMs ?? 0
            if let asr = env.asrMs {
                lastAsrMs = max(0, asr)
            }
            if let mt = env.mtMs {
                lastMtMs = max(0, mt)
            }
            isTranslatingMt = false

            if let idx = transcripts.firstIndex(where: { $0.serverId == segId }) {
                transcripts[idx].elapsedSec = elapsed
                transcripts[idx].src = srcText
                transcripts[idx].zh = zhText
                transcripts[idx].isProvisional = provisional
                transcripts[idx].asrMs = asrMs
                transcripts[idx].mtMs = mtMs
            } else if let replacesId = env.replacesId,
                      let idx = transcripts.firstIndex(where: { $0.serverId == replacesId }) {
                let existing = transcripts[idx]
                transcripts[idx] = TranscriptEntry(
                    id: existing.id,
                    serverId: segId,
                    elapsedSec: elapsed,
                    src: srcText,
                    zh: zhText,
                    isProvisional: provisional,
                    asrMs: asrMs,
                    mtMs: mtMs,
                    timestamp: existing.timestamp
                )
            } else {
                transcripts.append(
                    TranscriptEntry(
                        serverId: segId,
                        elapsedSec: elapsed,
                        src: srcText,
                        zh: zhText,
                        isProvisional: provisional,
                        asrMs: asrMs,
                        mtMs: mtMs
                    )
                )
            }
            interimSrc = ""
            interimZh = ""

        case "cleared", "stopped", "reset":
            if pendingAckEpoch > 0 {
                if let ackEpoch = env.clientEpoch {
                    if ackEpoch >= pendingAckEpoch {
                        pendingAckEpoch = 0
                    }
                } else {
                    pendingAckEpoch = 0
                }
            }
            if let sg = env.sessionGen {
                activeServerSessionGen = sg
            }

        case "error":
            lastError = env.message ?? "Unknown server error"

        default:
            break
        }
    }

    func updateCatalogs(from status: ServerStatus) {
        if let models = status.asrModels, !models.isEmpty {
            asrModels = models
        }
        if let models = status.localModels, !models.isEmpty {
            localModels = models
        }
        if let langs = status.sourceLanguages, !langs.isEmpty {
            sourceLanguages = langs
        }
        if let presets = status.domainPresets, !presets.isEmpty {
            domainPresets = presets
        }
    }

    // MARK: - /memory Polling

    private func startMemoryPolling() {
        memoryPollTimer?.invalidate()
        memoryPollTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                await self?.pollMemoryNow()
            }
        }
    }

    func pollMemoryNow() async {
        guard let url = URL(string: "http://127.0.0.1:\(activePort)/memory") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        do {
            let (data, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return }
            let stats = try JSONDecoder().decode(MemoryStats.self, from: data)
            self.memoryStats = stats
        } catch {
            // Keep last snapshot silently while server starts or reconnects
        }
    }

    // MARK: - Telemetry Helpers

    func activeAsrShortName(fallbackModelId: String) -> String {
        if serverStatus?.asrBackend == "whisperkit" {
            return "WhisperKit ANE"
        }
        let id = serverStatus?.asrModel ?? fallbackModelId
        if let matched = asrModels.first(where: { $0.id == id }) {
            return matched.shortName
        }
        return id.split(separator: "/").last.map(String.init) ?? id
    }

    func activeMtShortName(preferences: AppPreferences) -> String {
        if preferences.engine == "gemini" {
            return preferences.geminiModel
        }
        let id = serverStatus?.llmModel ?? preferences.localModel
        if let matched = localModels.first(where: { $0.id == id }) {
            return matched.shortName
        }
        return id.split(separator: "/").last.map(String.init) ?? id
    }

    func telemetryPillText(preferences: AppPreferences) -> String {
        let asrName = activeAsrShortName(fallbackModelId: preferences.asrModel)
        let mtName = activeMtShortName(preferences: preferences)
        let asrStr = lastAsrMs.map { "\($0)ms" } ?? "—"
        let mtStr = (isTranslatingMt && lastAsrMs != nil)
            ? "…"
            : (lastMtMs.map { "\($0)ms" } ?? "—")
        return "ASR (\(asrName)) \(asrStr) · MT (\(mtName)) \(mtStr)"
    }

    // MARK: - Overlay Line Builder

    func overlayLines(maxLines: Int) -> [OverlaySubtitleLine] {
        let cap = max(1, min(4, maxLines))
        let hasLive = !interimSrc.isEmpty || !interimZh.isEmpty
        let finalizedCap = hasLive ? max(0, cap - 1) : cap
        let recent = Array(transcripts.suffix(finalizedCap))

        var result: [OverlaySubtitleLine] = []
        for (idx, entry) in recent.enumerated() {
            let isNewestFinal = (idx == recent.count - 1) && !hasLive
            result.append(
                OverlaySubtitleLine(
                    zh: entry.zh,
                    src: entry.src,
                    state: isNewestFinal ? .current : .past
                )
            )
        }

        if hasLive {
            result.append(
                OverlaySubtitleLine(
                    zh: interimZh,
                    src: interimSrc,
                    state: .live
                )
            )
        }
        return result
    }

    // MARK: - Export Helpers

    func exportTXT() -> String {
        transcripts.map { entry in
            let ts = formatClock(entry.elapsedSec)
            if entry.zh.isEmpty {
                return "[\(ts)] \(entry.src)"
            }
            return "[\(ts)] \(entry.src)\n\(entry.zh)"
        }
        .joined(separator: "\n\n")
    }

    func exportSRT() -> String {
        guard !transcripts.isEmpty else { return "" }
        var blocks: [String] = []
        for (idx, entry) in transcripts.enumerated() {
            let start = max(0.0, entry.elapsedSec)
            let nextStart = (idx + 1 < transcripts.count) ? transcripts[idx + 1].elapsedSec : (start + 3.0)
            let end = max(start + 0.8, min(start + 6.0, nextStart))
            var lines: [String] = [
                "\(idx + 1)",
                "\(formatSRTTime(start)) --> \(formatSRTTime(end))",
            ]
            if !entry.zh.isEmpty {
                lines.append(entry.zh)
            }
            if !entry.src.isEmpty {
                lines.append(entry.src)
            }
            blocks.append(lines.joined(separator: "\n"))
        }
        return blocks.joined(separator: "\n\n") + "\n"
    }

    private func formatClock(_ seconds: Double) -> String {
        let total = max(0, Int(seconds.rounded()))
        let m = total / 60
        let s = total % 60
        return String(format: "%02d:%02d", m, s)
    }

    private func formatSRTTime(_ seconds: Double) -> String {
        let totalMs = max(0, Int((seconds * 1000.0).rounded()))
        let ms = totalMs % 1000
        let totalSec = totalMs / 1000
        let s = totalSec % 60
        let totalMin = totalSec / 60
        let m = totalMin % 60
        let h = totalMin / 60
        return String(format: "%02d:%02d:%02d,%03d", h, m, s, ms)
    }
}
