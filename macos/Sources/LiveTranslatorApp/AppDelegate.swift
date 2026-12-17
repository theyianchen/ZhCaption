import AppKit
import Combine
import Foundation

@MainActor
func applyCustomDockIcon() {
    let iconURL = Bundle.main.url(forResource: "AppIcon", withExtension: "png")
        ?? Bundle.main.url(forResource: "AppIcon", withExtension: "icns")
    guard let iconURL, let iconImage = NSImage(contentsOf: iconURL) else { return }

    NSApp.applicationIconImage = iconImage
    let dockTile = NSApp.dockTile
    let tileSize = dockTile.size
    let frame = NSRect(origin: .zero, size: (tileSize.width > 0 && tileSize.height > 0) ? tileSize : NSSize(width: 128, height: 128))
    let imageView = NSImageView(frame: frame)
    imageView.image = iconImage
    imageView.imageScaling = .scaleProportionallyUpOrDown
    dockTile.contentView = imageView
    dockTile.display()
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var preferences: AppPreferences!
    private var serverSupervisor: ServerSupervisor!
    private var captureEngine: CoreAudioCaptureEngine!
    private var client: LiveTranslatorClient!
    private var overlayController: SubtitleOverlayController!
    private var coordinator: AppCoordinator!
    private var windowController: TranscriptWindowController!
    private var menuBarController: MenuBarController!
    private var hotKeyManager: HotKeyManager!
    private var cancellables: Set<AnyCancellable> = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        applyCustomDockIcon()
        setupMainMenu()

        let prefs = AppPreferences()
        let supervisor = ServerSupervisor()
        let capture = CoreAudioCaptureEngine()
        let wsClient = LiveTranslatorClient()
        let overlay = SubtitleOverlayController(preferences: prefs, client: wsClient)

        let coord = AppCoordinator(
            preferences: prefs,
            serverSupervisor: supervisor,
            captureEngine: capture,
            client: wsClient,
            overlayController: overlay
        )
        let winController = TranscriptWindowController(coordinator: coord)

        overlay.onRequestOpenStyleTab = { [weak winController] in
            winController?.show(tab: .style)
        }

        let menuController = MenuBarController(coordinator: coord, windowController: winController)
        let hotKeys = HotKeyManager()
        hotKeys.onAction = { [weak coord, weak overlay, weak winController, weak prefs] action in
            switch action {
            case .toggleCapture:
                coord?.toggleCapture()
            case .toggleClickThrough:
                prefs?.clickThrough.toggle()
            case .toggleOverlay:
                overlay?.toggle()
            case .openWindow:
                winController?.show()
            }
        }
        hotKeys.registerAll()

        self.preferences = prefs
        self.serverSupervisor = supervisor
        self.captureEngine = capture
        self.client = wsClient
        self.overlayController = overlay
        self.coordinator = coord
        self.windowController = winController
        self.menuBarController = menuController
        self.hotKeyManager = hotKeys

        // Connect WebSocket as soon as backend is healthy.
        supervisor.$state
            .receive(on: DispatchQueue.main)
            .sink { [weak wsClient, weak prefs] state in
                guard case .running = state, let wsClient, let prefs else { return }
                if wsClient.connectionState == .disconnected {
                    wsClient.connect(port: prefs.serverPort, preferences: prefs)
                }
            }
            .store(in: &cancellables)

        supervisor.start(port: prefs.serverPort)
        winController.show()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        windowController?.show()
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        overlayController?.close()
        windowController?.closeForTermination()
        hotKeyManager?.unregisterAll()
        captureEngine?.stop()
        client?.disconnect()
        serverSupervisor?.shutdown()
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App menu (avoid ⌥⌘H Hide Others so global overlay hotkey ⌥⌘H stays free)
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: "ZhCaption")
        appMenu.addItem(withTitle: "Hide ZhCaption", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit ZhCaption", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // File menu
        let fileMenuItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileMenuItem.submenu = fileMenu
        mainMenu.addItem(fileMenuItem)

        // Edit menu
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // Window menu
        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
    }
}
