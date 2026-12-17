import AppKit
import CoreGraphics
import Foundation

// MARK: - Protocol Models

private enum OpacityMode: String, Decodable, Encodable, Sendable {
    case clear
    case tint
    case dark

    var next: OpacityMode {
        switch self {
        case .clear: return .tint
        case .tint: return .dark
        case .dark: return .clear
        }
    }

    var buttonTitle: String {
        switch self {
        case .clear: return "Clear"
        case .tint: return "Tint"
        case .dark: return "Dark"
        }
    }
}

private enum LineState: String, Decodable, Sendable {
    case past
    case current
    case live
}

private struct SubtitleLine: Decodable, Sendable {
    let zh: String
    let ja: String
    let state: LineState

    private enum CodingKeys: String, CodingKey {
        case zh, ja, state
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.zh = try container.decodeIfPresent(String.self, forKey: .zh) ?? ""
        self.ja = try container.decodeIfPresent(String.self, forKey: .ja) ?? ""
        self.state = try container.decodeIfPresent(LineState.self, forKey: .state) ?? .current
    }
}

private struct InboundMessage: Decodable, Sendable {
    let type: String
    let lines: [SubtitleLine]?
    let fontSize: Int?
    let showJa: Bool?
    let opacityMode: OpacityMode?
    let clickThrough: Bool?

    private enum CodingKeys: String, CodingKey {
        case type
        case lines
        case fontSize = "font_size"
        case showJa = "show_ja"
        case opacityMode = "opacity_mode"
        case clickThrough = "click_through"
    }
}

private struct OutboundSimpleEvent: Encodable, Sendable {
    let type: String
}

private struct OutboundPrefsEvent: Encodable, Sendable {
    let type: String
    let fontSize: Int
    let showJa: Bool
    let opacityMode: OpacityMode

    private enum CodingKeys: String, CodingKey {
        case type
        case fontSize = "font_size"
        case showJa = "show_ja"
        case opacityMode = "opacity_mode"
    }
}

private enum StdoutWriter {
    static func send<T: Encodable>(_ event: T) {
        let encoder = JSONEncoder()
        guard var data = try? encoder.encode(event) else { return }
        data.append(0x0A)
        try? FileHandle.standardOutput.write(contentsOf: data)
    }
}

// MARK: - Non-activating Controls

private final class NonActivatingButton: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        true
    }
}

private final class ToolbarPillView: NSView {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        true
    }

    override func draw(_ dirtyRect: NSRect) {
        let rect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let path = NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8)
        NSColor(calibratedRed: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 0.86).setFill()
        path.fill()
        NSColor.white.withAlphaComponent(0.18).setStroke()
        path.lineWidth = 1.0
        path.stroke()
    }
}

// MARK: - Overlay Panel

private final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

// MARK: - Overlay Content View

@MainActor
private protocol OverlayContentDelegate: AnyObject {
    func overlayDidChangePrefs(fontSize: Int, showJa: Bool, opacityMode: OpacityMode)
    func overlayDidRequestClose()
}

@MainActor
private final class OverlayContentView: NSView {
    weak var delegate: OverlayContentDelegate?

    var lines: [SubtitleLine] = [] {
        didSet { needsDisplay = true }
    }

    var fontSize: Int = 26 {
        didSet { needsDisplay = true }
    }

    var showJa: Bool = true {
        didSet {
            updateToolbarLabels()
            needsDisplay = true
        }
    }

    var opacityMode: OpacityMode = .clear {
        didSet {
            updateToolbarLabels()
            needsDisplay = true
        }
    }

    var clickThrough: Bool = false {
        didSet {
            if clickThrough {
                isHovering = false
                dragMode = .none
            }
            updateToolbarVisibility()
            needsDisplay = true
        }
    }

    private var isHovering: Bool = false {
        didSet {
            updateToolbarVisibility()
            needsDisplay = true
        }
    }

    private enum DragMode {
        case none
        case move
        case resize
    }

    private var dragMode: DragMode = .none
    private var dragStartMouse: NSPoint = .zero
    private var dragStartFrame: NSRect = .zero
    private var trackingAreaRef: NSTrackingArea?

    private let toolbarView = ToolbarPillView()
    private let btnFontDown = NonActivatingButton()
    private let btnFontUp = NonActivatingButton()
    private let btnToggleJa = NonActivatingButton()
    private let btnToggleOpacity = NonActivatingButton()
    private let btnClose = NonActivatingButton()

    private static let minPanelWidth: CGFloat = 320
    private static let minPanelHeight: CGFloat = 90
    private static let resizeZoneSize: CGFloat = 22
    private static let cornerRadius: CGFloat = 12

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupToolbar()
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        true
    }

    private func setupToolbar() {
        toolbarView.translatesAutoresizingMaskIntoConstraints = false
        toolbarView.isHidden = true
        addSubview(toolbarView)

        configureToolbarButton(btnFontDown, title: "A-", action: #selector(handleFontDown))
        configureToolbarButton(btnFontUp, title: "A+", action: #selector(handleFontUp))
        configureToolbarButton(btnToggleJa, title: "JP", action: #selector(handleToggleJa))
        configureToolbarButton(btnToggleOpacity, title: "Clear", action: #selector(handleToggleOpacity))
        configureToolbarButton(btnClose, title: "×", action: #selector(handleClose))

        let stack = NSStackView(views: [btnFontDown, btnFontUp, btnToggleJa, btnToggleOpacity, btnClose])
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = 4
        stack.translatesAutoresizingMaskIntoConstraints = false
        toolbarView.addSubview(stack)

        NSLayoutConstraint.activate([
            toolbarView.topAnchor.constraint(equalTo: topAnchor, constant: 8),
            toolbarView.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),
            stack.leadingAnchor.constraint(equalTo: toolbarView.leadingAnchor, constant: 6),
            stack.trailingAnchor.constraint(equalTo: toolbarView.trailingAnchor, constant: -6),
            stack.topAnchor.constraint(equalTo: toolbarView.topAnchor, constant: 3),
            stack.bottomAnchor.constraint(equalTo: toolbarView.bottomAnchor, constant: -3),
        ])

        updateToolbarLabels()
    }

    private func configureToolbarButton(_ button: NonActivatingButton, title: String, action: Selector) {
        button.title = title
        button.bezelStyle = .inline
        button.isBordered = false
        button.setButtonType(.momentaryPushIn)
        button.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        button.contentTintColor = .white
        button.target = self
        button.action = action
        button.translatesAutoresizingMaskIntoConstraints = false
        button.heightAnchor.constraint(equalToConstant: 20).isActive = true
        button.widthAnchor.constraint(greaterThanOrEqualToConstant: 22).isActive = true
    }

    private func updateToolbarLabels() {
        btnToggleOpacity.title = opacityMode.buttonTitle
        btnToggleJa.contentTintColor = showJa
            ? NSColor(calibratedRed: 0x93 / 255.0, green: 0xC5 / 255.0, blue: 0xFD / 255.0, alpha: 1.0)
            : NSColor.white.withAlphaComponent(0.48)
    }

    private func updateToolbarVisibility() {
        toolbarView.isHidden = clickThrough || !isHovering
    }

    @objc private func handleFontDown() {
        fontSize = max(16, fontSize - 2)
        delegate?.overlayDidChangePrefs(fontSize: fontSize, showJa: showJa, opacityMode: opacityMode)
    }

    @objc private func handleFontUp() {
        fontSize = min(44, fontSize + 2)
        delegate?.overlayDidChangePrefs(fontSize: fontSize, showJa: showJa, opacityMode: opacityMode)
    }

    @objc private func handleToggleJa() {
        showJa.toggle()
        delegate?.overlayDidChangePrefs(fontSize: fontSize, showJa: showJa, opacityMode: opacityMode)
    }

    @objc private func handleToggleOpacity() {
        opacityMode = opacityMode.next
        delegate?.overlayDidChangePrefs(fontSize: fontSize, showJa: showJa, opacityMode: opacityMode)
    }

    @objc private func handleClose() {
        delegate?.overlayDidRequestClose()
    }

    // MARK: Hover & Mouse Drag / Resize

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingAreaRef {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingAreaRef = area
    }

    override func mouseEntered(with event: NSEvent) {
        guard !clickThrough else { return }
        isHovering = true
    }

    override func mouseExited(with event: NSEvent) {
        isHovering = false
    }

    override func mouseDown(with event: NSEvent) {
        guard !clickThrough, let panel = window else { return }
        let localPt = convert(event.locationInWindow, from: nil)
        dragStartMouse = NSEvent.mouseLocation
        dragStartFrame = panel.frame

        if localPt.x >= bounds.width - Self.resizeZoneSize && localPt.y <= Self.resizeZoneSize {
            dragMode = .resize
        } else {
            dragMode = .move
        }
    }

    override func mouseDragged(with event: NSEvent) {
        guard !clickThrough, let panel = window else { return }
        let current = NSEvent.mouseLocation
        let dx = current.x - dragStartMouse.x
        let dy = current.y - dragStartMouse.y

        switch dragMode {
        case .none:
            break
        case .move:
            panel.setFrameOrigin(NSPoint(x: dragStartFrame.origin.x + dx, y: dragStartFrame.origin.y + dy))
        case .resize:
            let newW = max(Self.minPanelWidth, dragStartFrame.width + dx)
            let newH = max(Self.minPanelHeight, dragStartFrame.height - dy)
            let newY = dragStartFrame.maxY - newH
            panel.setFrame(NSRect(x: dragStartFrame.minX, y: newY, width: newW, height: newH), display: true)
        }
    }

    override func mouseUp(with event: NSEvent) {
        dragMode = .none
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)

        drawBackground()
        drawHoverChrome()
        drawSubtitles()
    }

    private func drawBackground() {
        NSColor.clear.setFill()
        bounds.fill(using: .copy)

        let bgPath = NSBezierPath(roundedRect: bounds, xRadius: Self.cornerRadius, yRadius: Self.cornerRadius)
        switch opacityMode {
        case .clear:
            if clickThrough {
                NSColor.clear.setFill()
            } else {
                // Near-zero alpha ensures WindowServer hit-tests hover & drag on clear overlays.
                NSColor.black.withAlphaComponent(0.01).setFill()
            }
            bgPath.fill()
        case .tint:
            NSColor.black.withAlphaComponent(0.36).setFill()
            bgPath.fill()
        case .dark:
            NSColor(calibratedRed: 11.0 / 255.0, green: 14.0 / 255.0, blue: 20.0 / 255.0, alpha: 0.78).setFill()
            bgPath.fill()
        }
    }

    private func drawHoverChrome() {
        guard isHovering && !clickThrough else { return }

        let outlineRect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let outlinePath = NSBezierPath(roundedRect: outlineRect, xRadius: Self.cornerRadius, yRadius: Self.cornerRadius)
        NSColor.white.withAlphaComponent(0.24).setStroke()
        outlinePath.lineWidth = 1.0
        outlinePath.stroke()

        // Bottom-right diagonal resize grip
        let gripColor = NSColor.white.withAlphaComponent(0.48)
        gripColor.setStroke()
        let gripPath = NSBezierPath()
        gripPath.lineWidth = 1.4
        gripPath.lineCapStyle = .round
        let w = bounds.width
        for offset in [CGFloat(6), CGFloat(11), CGFloat(16)] {
            gripPath.move(to: NSPoint(x: w - offset, y: 4))
            gripPath.line(to: NSPoint(x: w - 4, y: offset))
        }
        gripPath.stroke()
    }

    private func drawSubtitles() {
        let padX: CGFloat = 20
        let bottomPad: CGFloat = 14
        let topLimit: CGFloat = bounds.height - 34
        let contentWidth = max(40, bounds.width - padX * 2)

        if lines.isEmpty {
            drawEmptyHint(contentWidth: contentWidth, padX: padX, bottomPad: bottomPad, topLimit: topLimit)
            return
        }

        let zhSize = CGFloat(max(16, min(44, fontSize)))
        let jaSize = CGFloat(max(12.0, round(Double(zhSize) * 0.68)))

        let zhFont = NSFont(name: "PingFangTC-Semibold", size: zhSize)
            ?? NSFont.systemFont(ofSize: zhSize, weight: .semibold)
        let jaFont = NSFont(name: "HiraginoSans-W5", size: jaSize)
            ?? NSFont.systemFont(ofSize: jaSize, weight: .medium)

        var cursorY = bottomPad
        let lineSpacing: CGFloat = 8
        let zhJaGap: CGFloat = 2

        for line in lines.reversed() {
            let alpha: CGFloat = (line.state == .past) ? 0.78 : 1.0
            let zhText = line.zh.isEmpty && line.state == .live ? "…" : line.zh
            let jaText = showJa ? line.ja : ""

            let zhAttr: NSAttributedString? = zhText.isEmpty ? nil : makeAttributedLine(
                text: zhText,
                font: zhFont,
                fillColor: zhColor(for: line.state, alpha: alpha),
                strokeWidth: -3.2,
                alpha: alpha
            )
            let jaAttr: NSAttributedString? = jaText.isEmpty ? nil : makeAttributedLine(
                text: jaText,
                font: jaFont,
                fillColor: NSColor(calibratedRed: 0xE2 / 255.0, green: 0xE8 / 255.0, blue: 0xF0 / 255.0, alpha: alpha),
                strokeWidth: -2.6,
                alpha: alpha
            )

            let jaHeight = jaAttr.map { measureHeight($0, width: contentWidth) } ?? 0
            let zhHeight = zhAttr.map { measureHeight($0, width: contentWidth) } ?? 0
            let gap = (jaHeight > 0 && zhHeight > 0) ? zhJaGap : 0
            let blockHeight = jaHeight + gap + zhHeight

            if blockHeight <= 0 { continue }
            if cursorY > bottomPad && cursorY + blockHeight > topLimit {
                break
            }

            var drawY = cursorY
            if let jaAttr {
                let jaRect = NSRect(x: padX, y: drawY, width: contentWidth, height: jaHeight)
                jaAttr.draw(with: jaRect, options: [.usesLineFragmentOrigin, .usesFontLeading])
                drawY += jaHeight + gap
            }
            if let zhAttr {
                let zhRect = NSRect(x: padX, y: drawY, width: contentWidth, height: zhHeight)
                zhAttr.draw(with: zhRect, options: [.usesLineFragmentOrigin, .usesFontLeading])
            }

            cursorY += blockHeight + lineSpacing
        }
    }

    private func drawEmptyHint(contentWidth: CGFloat, padX: CGFloat, bottomPad: CGFloat, topLimit: CGFloat) {
        let hintFont = NSFont.systemFont(ofSize: 15, weight: .medium)
        let hintAttr = makeAttributedLine(
            text: "Waiting for Japanese speech… (drag to position)",
            font: hintFont,
            fillColor: NSColor(calibratedRed: 0xCB / 255.0, green: 0xD5 / 255.0, blue: 0xE1 / 255.0, alpha: 0.85),
            strokeWidth: -2.4,
            alpha: 0.85
        )
        let h = measureHeight(hintAttr, width: contentWidth)
        let available = max(h, topLimit - bottomPad)
        let y = bottomPad + max(0, (available - h) * 0.5)
        let rect = NSRect(x: padX, y: y, width: contentWidth, height: h)
        hintAttr.draw(with: rect, options: [.usesLineFragmentOrigin, .usesFontLeading])
    }

    private func zhColor(for state: LineState, alpha: CGFloat) -> NSColor {
        if state == .live {
            return NSColor(calibratedRed: 0x93 / 255.0, green: 0xC5 / 255.0, blue: 0xFD / 255.0, alpha: alpha)
        }
        return NSColor.white.withAlphaComponent(alpha)
    }

    private func makeAttributedLine(
        text: String,
        font: NSFont,
        fillColor: NSColor,
        strokeWidth: CGFloat,
        alpha: CGFloat
    ) -> NSAttributedString {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        paragraph.lineBreakMode = .byWordWrapping

        let shadow = NSShadow()
        shadow.shadowBlurRadius = 4.0
        shadow.shadowOffset = NSSize(width: 0, height: -1.5)
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.88 * alpha)

        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: fillColor,
            .strokeColor: NSColor.black.withAlphaComponent(0.92 * alpha),
            .strokeWidth: strokeWidth,
            .paragraphStyle: paragraph,
            .shadow: shadow,
        ]
        return NSAttributedString(string: text, attributes: attrs)
    }

    private func measureHeight(_ attr: NSAttributedString, width: CGFloat) -> CGFloat {
        let rect = attr.boundingRect(
            with: NSSize(width: width, height: .greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading]
        )
        return ceil(rect.height)
    }
}

// MARK: - App & Stdin Coordinator

@MainActor
private final class OverlayController: NSObject, NSApplicationDelegate, OverlayContentDelegate {
    static let shared = OverlayController()

    private var panel: OverlayPanel?
    private var contentView: OverlayContentView?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let visibleFrame = NSScreen.main?.visibleFrame
            ?? NSScreen.screens.first?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1280, height: 800)

        let width = min(920, visibleFrame.width * 0.72)
        let height: CGFloat = 170
        let x = visibleFrame.midX - width * 0.5
        let y = visibleFrame.minY + 56
        let initialRect = NSRect(x: x, y: y, width: width, height: height)

        let panel = OverlayPanel(
            contentRect: initialRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isMovableByWindowBackground = false
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.ignoresMouseEvents = false

        let view = OverlayContentView(frame: NSRect(origin: .zero, size: initialRect.size))
        view.autoresizingMask = [.width, .height]
        view.delegate = self
        panel.contentView = view
        panel.orderFrontRegardless()

        self.panel = panel
        self.contentView = view

        StdoutWriter.send(OutboundSimpleEvent(type: "ready"))
        startStdinReader()
    }

    func overlayDidChangePrefs(fontSize: Int, showJa: Bool, opacityMode: OpacityMode) {
        StdoutWriter.send(
            OutboundPrefsEvent(
                type: "prefs",
                fontSize: fontSize,
                showJa: showJa,
                opacityMode: opacityMode
            )
        )
    }

    func overlayDidRequestClose() {
        StdoutWriter.send(OutboundSimpleEvent(type: "closed"))
        panel?.orderOut(nil)
        NSApp.terminate(nil)
    }

    private func startStdinReader() {
        DispatchQueue.global(qos: .userInitiated).async {
            let decoder = JSONDecoder()
            while let line = readLine(strippingNewline: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                guard let data = trimmed.data(using: .utf8),
                      let msg = try? decoder.decode(InboundMessage.self, from: data)
                else {
                    continue
                }
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        OverlayController.shared.handleInbound(msg)
                    }
                }
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    OverlayController.shared.terminateFromStdinEof()
                }
            }
        }
    }

    private func handleInbound(_ msg: InboundMessage) {
        switch msg.type {
        case "render":
            guard let panel, let view = contentView else { return }
            if let lines = msg.lines {
                view.lines = lines
            }
            if let size = msg.fontSize {
                view.fontSize = max(16, min(44, size))
            }
            if let showJa = msg.showJa {
                view.showJa = showJa
            }
            if let opacityMode = msg.opacityMode {
                view.opacityMode = opacityMode
            }
            if let clickThrough = msg.clickThrough {
                panel.ignoresMouseEvents = clickThrough
                view.clickThrough = clickThrough
            }
        case "close":
            panel?.orderOut(nil)
            NSApp.terminate(nil)
        default:
            break
        }
    }

    private func terminateFromStdinEof() {
        panel?.orderOut(nil)
        NSApp.terminate(nil)
    }
}

// MARK: - Entry Point

signal(SIGPIPE, SIG_IGN)
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.delegate = OverlayController.shared
app.run()
