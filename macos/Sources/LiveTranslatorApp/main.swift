import AppKit
import Darwin

signal(SIGPIPE, SIG_IGN)
MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    app.run()
}
