import Combine
import Darwin
import Foundation

@MainActor
final class ServerSupervisor: ObservableObject {
    enum State: Equatable {
        case starting
        case running
        case error(String)

        var label: String {
            switch self {
            case .starting: return "Starting backend…"
            case .running: return "Backend running"
            case .error(let message): return "Backend error: \(message)"
            }
        }
    }

    @Published private(set) var state: State = .starting
    @Published private(set) var projectDir: URL?
    @Published private(set) var ownsProcess: Bool = false

    let logFileURL: URL
    private var serverProcess: Process?
    private var logFileHandle: FileHandle?
    private var startupTask: Task<Void, Never>?

    init() {
        let logsDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/LiveTranslator", isDirectory: true)
        try? FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
        self.logFileURL = logsDir.appendingPathComponent("server.log")
    }

    func start(port: Int) {
        startupTask?.cancel()
        state = .starting
        projectDir = resolveProjectDirectory()

        startupTask = Task { [weak self] in
            guard let self else { return }
            await self.bootstrap(port: port)
        }
    }

    func restart(port: Int) {
        shutdown()
        start(port: port)
    }

    func shutdown() {
        startupTask?.cancel()
        startupTask = nil

        guard ownsProcess, let process = serverProcess else {
            ownsProcess = false
            serverProcess = nil
            return
        }

        if process.isRunning {
            let pid = process.processIdentifier
            kill(pid, SIGTERM)

            let deadline = Date().addingTimeInterval(2.5)
            while process.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if process.isRunning {
                kill(pid, SIGKILL)
                process.waitUntilExit()
            }
        }

        try? logFileHandle?.close()
        logFileHandle = nil
        serverProcess = nil
        ownsProcess = false
    }

    // MARK: - Project Resolution & Health Check

    func resolveProjectDirectory() -> URL? {
        let fm = FileManager.default

        func isValidProjectDir(_ url: URL) -> Bool {
            let serverPy = url.appendingPathComponent("server.py").path
            let venvPython = url.appendingPathComponent(".venv/bin/python").path
            return fm.fileExists(atPath: serverPy) && fm.isExecutableFile(atPath: venvPython)
        }

        // 1. Environment variable override
        if let envPath = ProcessInfo.processInfo.environment["LIVE_TRANSLATOR_PROJECT_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envPath.isEmpty {
            let url = URL(fileURLWithPath: (envPath as NSString).expandingTildeInPath, isDirectory: true)
            if isValidProjectDir(url) {
                return url
            }
        }

        // 2. Walk up from Bundle.main.bundleURL (up to 4+ parents to cover .app and SwiftPM .build)
        var candidate = Bundle.main.bundleURL.standardizedFileURL
        for _ in 0..<6 {
            if isValidProjectDir(candidate) {
                return candidate
            }
            let parent = candidate.deletingLastPathComponent()
            if parent.path == candidate.path { break }
            candidate = parent
        }

        // Also check current working directory when launched from terminal
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        if isValidProjectDir(cwd) {
            return cwd
        }

        // 3. ~/Library/Application Support/LiveTranslator/project_dir
        let appSupportFile = fm.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/LiveTranslator/project_dir")
        if let content = try? String(contentsOf: appSupportFile, encoding: .utf8) {
            let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                let url = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath, isDirectory: true)
                if isValidProjectDir(url) {
                    return url
                }
            }
        }

        return nil
    }

    private func bootstrap(port: Int) async {
        if await checkHealth(port: port) != nil {
            ownsProcess = false
            state = .running
            return
        }

        guard let dir = projectDir ?? resolveProjectDirectory() else {
            state = .error("Could not locate jp-live-translator project directory (server.py + .venv/bin/python). Run scripts/install_app.sh or set LIVE_TRANSLATOR_PROJECT_DIR.")
            return
        }
        self.projectDir = dir

        do {
            try spawnServer(projectDir: dir, port: port)
        } catch {
            state = .error("Failed to launch Python backend: \(error.localizedDescription)")
            return
        }

        let deadline = Date().addingTimeInterval(35.0)
        while !Task.isCancelled && Date() < deadline {
            if let proc = serverProcess, !proc.isRunning {
                let status = proc.terminationStatus
                state = .error("Backend exited early (code \(status)). Check \(logFileURL.path)")
                ownsProcess = false
                return
            }
            if await checkHealth(port: port) != nil {
                state = .running
                return
            }
            try? await Task.sleep(nanoseconds: 350_000_000)
        }

        if !Task.isCancelled {
            state = .error("Timed out waiting for backend /health on port \(port). Check \(logFileURL.path)")
        }
    }

    private func spawnServer(projectDir: URL, port: Int) throws {
        trimLogFileIfNeeded(maxLines: 2000)
        if !FileManager.default.fileExists(atPath: logFileURL.path) {
            FileManager.default.createFile(atPath: logFileURL.path, contents: nil)
        }

        let handle = try FileHandle(forWritingTo: logFileURL)
        try handle.seekToEnd()
        if let banner = "\n--- LiveTranslatorApp launched backend at \(ISO8601DateFormatter().string(from: Date())) (port \(port)) ---\n".data(using: .utf8) {
            try? handle.write(contentsOf: banner)
        }

        let pythonURL = projectDir.appendingPathComponent(".venv/bin/python")
        let proc = Process()
        proc.executableURL = pythonURL
        proc.currentDirectoryURL = projectDir
        proc.arguments = [
            "-m", "uvicorn",
            "server:app",
            "--host", "127.0.0.1",
            "--port", String(port),
        ]

        var env = ProcessInfo.processInfo.environment
        env["NATIVE_OVERLAY_ENABLED"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env
        proc.standardOutput = handle
        proc.standardError = handle

        proc.terminationHandler = { [weak self] terminated in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.ownsProcess && self.serverProcess === terminated {
                    self.ownsProcess = false
                    if case .running = self.state {
                        self.state = .error("Backend terminated (code \(terminated.terminationStatus)).")
                    }
                }
            }
        }

        try proc.run()
        self.logFileHandle = handle
        self.serverProcess = proc
        self.ownsProcess = true
    }

    private func trimLogFileIfNeeded(maxLines: Int) {
        guard let content = try? String(contentsOf: logFileURL, encoding: .utf8) else { return }
        let lines = content.components(separatedBy: .newlines)
        guard lines.count > maxLines else { return }
        let kept = lines.suffix(maxLines).joined(separator: "\n") + "\n"
        try? kept.data(using: .utf8)?.write(to: logFileURL, options: .atomic)
    }

    func checkHealth(port: Int) async -> ServerStatus? {
        guard let url = URL(string: "http://127.0.0.1:\(port)/health") else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.0
        do {
            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                return nil
            }
            return try JSONDecoder().decode(ServerStatus.self, from: data)
        } catch {
            return nil
        }
    }
}
