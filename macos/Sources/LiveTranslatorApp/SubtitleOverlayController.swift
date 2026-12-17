import AppKit
import Combine
import Foundation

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
        NSColor(calibratedRed: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 0.88).setFill()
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

// MARK: - Shared Subtitle Renderer

@MainActor
enum SubtitleDrawing {
    static func resolveFont(family: String, size: CGFloat, weight: SubtitleFontWeight) -> NSFont {
        let descriptor = NSFontDescriptor(fontAttributes: [
            .family: family,
            .traits: [NSFontDescriptor.TraitKey.weight: weight.nsFontWeight.rawValue],
        ])
        if let matched = NSFont(descriptor: descriptor, size: size) {
            return matched
        }
        if let named = NSFont(name: family, size: size) {
            return named
        }
        return NSFont.systemFont(ofSize: size, weight: weight.nsFontWeight)
    }

    static func drawBackground(
        in bounds: NSRect,
        cornerRadius: CGFloat,
        backgroundColorHex: String,
        backgroundOpacity: Double,
        clickThrough: Bool
    ) {
        NSColor.clear.setFill()
        bounds.fill(using: .copy)

        if !clickThrough {
            // Near-zero alpha ensures WindowServer hit-tests hover & drag across the overlay
            // without darkening the video underneath.
            let bgPath = NSBezierPath(roundedRect: bounds, xRadius: cornerRadius, yRadius: cornerRadius)
            NSColor.black.withAlphaComponent(0.01).setFill()
            bgPath.fill()
        }
    }

    static func measureTextSize(_ attr: NSAttributedString, maxWidth: CGFloat) -> NSSize {
        let storage = NSTextStorage(attributedString: attr)
        let layoutManager = NSLayoutManager()
        let textContainer = NSTextContainer(size: NSSize(width: max(1, maxWidth), height: .greatestFiniteMagnitude))
        textContainer.lineFragmentPadding = 0
        layoutManager.addTextContainer(textContainer)
        storage.addLayoutManager(layoutManager)
        layoutManager.ensureLayout(for: textContainer)
        let used = layoutManager.usedRect(for: textContainer)
        return NSSize(width: ceil(used.width), height: ceil(used.height))
    }

    static func drawSubtitles(
        in bounds: NSRect,
        lines: [OverlaySubtitleLine],
        preferences: AppPreferences,
        emptyHint: String = "Waiting for speech… (drag to position)"
    ) {
        let padX: CGFloat = 20
        let bottomPad: CGFloat = bounds.minY + 14
        let topLimit: CGFloat = bounds.maxY - 34
        let contentWidth = max(40, bounds.width - padX * 2)
        let baseBg = NSColor(hex: preferences.backgroundColorHex)
            ?? NSColor(calibratedRed: 11.0 / 255.0, green: 14.0 / 255.0, blue: 20.0 / 255.0, alpha: 1.0)

        if lines.isEmpty {
            drawEmptyHint(
                text: emptyHint,
                bounds: bounds,
                contentWidth: contentWidth,
                padX: padX,
                bottomPad: bottomPad,
                topLimit: topLimit,
                baseBackgroundColor: baseBg,
                preferences: preferences
            )
            return
        }

        let zhFontSize = CGFloat(max(16.0, min(56.0, preferences.fontSize)))
        let srcFontSize = CGFloat(max(12.0, round(Double(zhFontSize) * 0.66)))

        let zhFont = resolveFont(family: preferences.fontFamily, size: zhFontSize, weight: preferences.fontWeight)
        let srcWeight: SubtitleFontWeight = (preferences.fontWeight == .heavy || preferences.fontWeight == .bold) ? .medium : .regular
        let srcFont = resolveFont(family: preferences.fontFamily, size: srcFontSize, weight: srcWeight)

        let baseZhColor = NSColor(hex: preferences.zhColorHex) ?? .white
        let baseSrcColor = NSColor(hex: preferences.srcColorHex) ?? NSColor(calibratedRed: 0xE2 / 255.0, green: 0xE8 / 255.0, blue: 0xF0 / 255.0, alpha: 1.0)
        let baseOutlineColor = NSColor(hex: preferences.outlineColorHex) ?? .black

        let zhStrokeWidth = -CGFloat(preferences.outlineWidth)
        let srcStrokeWidth = -CGFloat(max(0.0, preferences.outlineWidth * 0.82))

        var cursorY = bottomPad
        let lineSpacing: CGFloat = 6
        let zhSrcGap: CGFloat = 2
        let pillPadX: CGFloat = max(10, round(zhFontSize * 0.42))
        let pillPadY: CGFloat = max(5, round(zhFontSize * 0.18))
        let strokeAllowance = ceil(CGFloat(preferences.outlineWidth) * 0.5)

        let visibleSlice = Array(lines.suffix(max(1, min(4, preferences.maxVisibleLines))))

        for line in visibleSlice.reversed() {
            let alpha: CGFloat = (line.state == .past) ? 0.78 : 1.0
            let zhText = line.zh.isEmpty && line.state == .live ? "…" : line.zh
            let srcText = preferences.showSourceText ? line.src : ""

            let zhFill: NSColor = (line.state == .live)
                ? NSColor(calibratedRed: 0x93 / 255.0, green: 0xC5 / 255.0, blue: 0xFD / 255.0, alpha: alpha)
                : baseZhColor.withAlphaComponent(alpha)

            let zhAttr: NSAttributedString? = zhText.isEmpty ? nil : makeAttributedLine(
                text: zhText,
                font: zhFont,
                fillColor: zhFill,
                outlineColor: baseOutlineColor.withAlphaComponent(0.92 * alpha),
                strokeWidth: zhStrokeWidth,
                alpha: alpha
            )

            let srcAttr: NSAttributedString? = srcText.isEmpty ? nil : makeAttributedLine(
                text: srcText,
                font: srcFont,
                fillColor: baseSrcColor.withAlphaComponent(alpha),
                outlineColor: baseOutlineColor.withAlphaComponent(0.92 * alpha),
                strokeWidth: srcStrokeWidth,
                alpha: alpha
            )

            let srcSize = srcAttr.map { measureTextSize($0, maxWidth: contentWidth) } ?? .zero
            let zhSize = zhAttr.map { measureTextSize($0, maxWidth: contentWidth) } ?? .zero
            let gap = (srcSize.height > 0 && zhSize.height > 0) ? zhSrcGap : 0
            let textWidth = min(contentWidth, max(zhSize.width, srcSize.width))
            let textHeight = srcSize.height + gap + zhSize.height

            if textHeight <= 0 || textWidth <= 0 { continue }

            let pillWidth = min(bounds.width - 12, textWidth + (pillPadX + strokeAllowance) * 2)
            let pillHeight = textHeight + (pillPadY + strokeAllowance) * 2
            let pillX = bounds.minX + floor((bounds.width - pillWidth) * 0.5)
            let pillRect = NSRect(x: pillX, y: cursorY, width: pillWidth, height: pillHeight)

            if cursorY > bottomPad && cursorY + pillHeight > topLimit {
                break
            }

            if preferences.backgroundOpacity > 0.001 {
                let pillAlpha = CGFloat(preferences.backgroundOpacity) * (line.state == .past ? 0.85 : 1.0)
                baseBg.withAlphaComponent(pillAlpha).setFill()
                NSBezierPath(roundedRect: pillRect, xRadius: 8, yRadius: 8).fill()
            }

            var drawY = pillRect.minY + pillPadY + strokeAllowance
            if let srcAttr {
                let srcRect = NSRect(x: bounds.minX + padX, y: drawY, width: contentWidth, height: srcSize.height)
                srcAttr.draw(with: srcRect, options: [.usesLineFragmentOrigin, .usesFontLeading])
                drawY += srcSize.height + gap
            }
            if let zhAttr {
                let zhRect = NSRect(x: bounds.minX + padX, y: drawY, width: contentWidth, height: zhSize.height)
                zhAttr.draw(with: zhRect, options: [.usesLineFragmentOrigin, .usesFontLeading])
            }

            cursorY += pillHeight + lineSpacing
        }
    }

    private static func drawEmptyHint(
        text: String,
        bounds: NSRect,
        contentWidth: CGFloat,
        padX: CGFloat,
        bottomPad: CGFloat,
        topLimit: CGFloat,
        baseBackgroundColor: NSColor,
        preferences: AppPreferences
    ) {
        let hintFont = NSFont.systemFont(ofSize: 15, weight: .medium)
        let outlineColor = (NSColor(hex: preferences.outlineColorHex) ?? .black).withAlphaComponent(0.85)
        let hintStroke = max(1.0, preferences.outlineWidth * 0.8)
        let hintAttr = makeAttributedLine(
            text: text,
            font: hintFont,
            fillColor: NSColor(calibratedRed: 0xCB / 255.0, green: 0xD5 / 255.0, blue: 0xE1 / 255.0, alpha: 0.85),
            outlineColor: outlineColor,
            strokeWidth: -CGFloat(hintStroke),
            alpha: 0.85
        )
        let hintSize = measureTextSize(hintAttr, maxWidth: contentWidth)
        let pillPadX: CGFloat = 12
        let pillPadY: CGFloat = 6
        let strokeAllowance = ceil(CGFloat(hintStroke) * 0.5)
        let pillWidth = min(bounds.width - 12, hintSize.width + (pillPadX + strokeAllowance) * 2)
        let pillHeight = hintSize.height + (pillPadY + strokeAllowance) * 2
        let available = max(pillHeight, topLimit - bottomPad)
        let pillY = bottomPad + max(0, (available - pillHeight) * 0.5)
        let pillX = bounds.minX + floor((bounds.width - pillWidth) * 0.5)
        let pillRect = NSRect(x: pillX, y: pillY, width: pillWidth, height: pillHeight)

        if preferences.backgroundOpacity > 0.001 {
            baseBackgroundColor.withAlphaComponent(CGFloat(preferences.backgroundOpacity)).setFill()
            NSBezierPath(roundedRect: pillRect, xRadius: 8, yRadius: 8).fill()
        }

        let rect = NSRect(
            x: bounds.minX + padX,
            y: pillRect.minY + pillPadY + strokeAllowance,
            width: contentWidth,
            height: hintSize.height
        )
        hintAttr.draw(with: rect, options: [.usesLineFragmentOrigin, .usesFontLeading])
    }

    private static func makeAttributedLine(
        text: String,
        font: NSFont,
        fillColor: NSColor,
        outlineColor: NSColor,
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

        var attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: fillColor,
            .paragraphStyle: paragraph,
            .shadow: shadow,
        ]
        if abs(strokeWidth) > 0.05 {
            attrs[.strokeColor] = outlineColor
            attrs[.strokeWidth] = strokeWidth
        }
        return NSAttributedString(string: text, attributes: attrs)
    }
}

// MARK: - Overlay Content View

@MainActor
private protocol OverlayContentDelegate: AnyObject {
    func overlayDidChangeFontSize(_ newSize: Double)
    func overlayDidToggleSourceText()
    func overlayDidCycleOpacity()
    func overlayDidToggleClickThrough()
    func overlayDidRequestStyleTab()
    func overlayDidRequestClose()
    func overlayDidUpdateFrame(_ frame: NSRect)
    func overlayDidChangeHover(_ hovering: Bool)
}

@MainActor
private final class OverlayContentView: NSView {
    weak var delegate: OverlayContentDelegate?
    unowned let preferences: AppPreferences

    var lines: [OverlaySubtitleLine] = [] {
        didSet { needsDisplay = true }
    }

    var isAutoHidden: Bool = false {
        didSet { needsDisplay = true }
    }

    var sourceShortLabel: String = "JP" {
        didSet { updateToolbarLabels() }
    }

    private var isHovering: Bool = false {
        didSet {
            updateToolbarVisibility()
            needsDisplay = true
            if oldValue != isHovering {
                delegate?.overlayDidChangeHover(isHovering)
            }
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
    private let btnToggleSrc = NonActivatingButton()
    private let btnToggleOpacity = NonActivatingButton()
    private let btnLock = NonActivatingButton()
    private let btnStyle = NonActivatingButton()
    private let btnClose = NonActivatingButton()

    private static let minPanelWidth: CGFloat = 320
    private static let minPanelHeight: CGFloat = 90
    private static let resizeZoneSize: CGFloat = 22
    private static let cornerRadius: CGFloat = 12

    init(frame frameRect: NSRect, preferences: AppPreferences) {
        self.preferences = preferences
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

    func refreshStyle() {
        if preferences.clickThrough {
            isHovering = false
            dragMode = .none
        }
        updateToolbarLabels()
        updateToolbarVisibility()
        needsDisplay = true
    }

    private func setupToolbar() {
        toolbarView.translatesAutoresizingMaskIntoConstraints = false
        toolbarView.isHidden = true
        addSubview(toolbarView)

        configureToolbarButton(btnFontDown, title: "A-", action: #selector(handleFontDown))
        configureToolbarButton(btnFontUp, title: "A+", action: #selector(handleFontUp))
        configureToolbarButton(btnToggleSrc, title: sourceShortLabel, action: #selector(handleToggleSrc))
        configureToolbarButton(btnToggleOpacity, title: "Clear", action: #selector(handleToggleOpacity))
        configureToolbarButton(btnLock, title: "Lock", action: #selector(handleToggleLock))
        configureToolbarButton(btnStyle, title: "Style", action: #selector(handleOpenStyle))
        configureToolbarButton(btnClose, title: "×", action: #selector(handleClose))

        let stack = NSStackView(views: [
            btnFontDown, btnFontUp, btnToggleSrc, btnToggleOpacity, btnLock, btnStyle, btnClose,
        ])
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
        button.widthAnchor.constraint(greaterThanOrEqualToConstant: 24).isActive = true
    }

    private func updateToolbarLabels() {
        btnToggleOpacity.title = preferences.currentOpacityPreset.buttonTitle
        btnToggleSrc.title = sourceShortLabel
        btnToggleSrc.contentTintColor = preferences.showSourceText
            ? NSColor(calibratedRed: 0x93 / 255.0, green: 0xC5 / 255.0, blue: 0xFD / 255.0, alpha: 1.0)
            : NSColor.white.withAlphaComponent(0.48)
        btnLock.contentTintColor = preferences.clickThrough
            ? NSColor(calibratedRed: 0xFB / 255.0, green: 0xBF / 255.0, blue: 0x24 / 255.0, alpha: 1.0)
            : .white
    }

    private func updateToolbarVisibility() {
        toolbarView.isHidden = preferences.clickThrough || !isHovering
    }

    @objc private func handleFontDown() {
        let next = max(16.0, preferences.fontSize - 2.0)
        delegate?.overlayDidChangeFontSize(next)
    }

    @objc private func handleFontUp() {
        let next = min(56.0, preferences.fontSize + 2.0)
        delegate?.overlayDidChangeFontSize(next)
    }

    @objc private func handleToggleSrc() {
        delegate?.overlayDidToggleSourceText()
    }

    @objc private func handleToggleOpacity() {
        delegate?.overlayDidCycleOpacity()
    }

    @objc private func handleToggleLock() {
        delegate?.overlayDidToggleClickThrough()
    }

    @objc private func handleOpenStyle() {
        delegate?.overlayDidRequestStyleTab()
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
        guard !preferences.clickThrough else { return }
        isHovering = true
    }

    override func mouseExited(with event: NSEvent) {
        isHovering = false
    }

    override func mouseDown(with event: NSEvent) {
        guard !preferences.clickThrough, let panel = window else { return }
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
        guard !preferences.clickThrough, let panel = window else { return }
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
        if dragMode != .none, let panel = window {
            delegate?.overlayDidUpdateFrame(panel.frame)
        }
        dragMode = .none
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)

        SubtitleDrawing.drawBackground(
            in: bounds,
            cornerRadius: Self.cornerRadius,
            backgroundColorHex: preferences.backgroundColorHex,
            backgroundOpacity: preferences.backgroundOpacity,
            clickThrough: preferences.clickThrough
        )
        drawHoverChrome()
        if isAutoHidden {
            if isHovering && !preferences.clickThrough {
                SubtitleDrawing.drawSubtitles(
                    in: bounds,
                    lines: [],
                    preferences: preferences,
                    emptyHint: "Overlay armed (drag to position)"
                )
            }
        } else {
            SubtitleDrawing.drawSubtitles(in: bounds, lines: lines, preferences: preferences)
        }
    }

    private func drawHoverChrome() {
        guard isHovering && !preferences.clickThrough else { return }

        let outlineRect = bounds.insetBy(dx: 0.5, dy: 0.5)
        let outlinePath = NSBezierPath(roundedRect: outlineRect, xRadius: Self.cornerRadius, yRadius: Self.cornerRadius)
        let dashPattern: [CGFloat] = [5.0, 4.0]
        outlinePath.setLineDash(dashPattern, count: dashPattern.count, phase: 0)
        NSColor.white.withAlphaComponent(0.35).setStroke()
        outlinePath.lineWidth = 1.0
        outlinePath.stroke()

        // Bottom-right diagonal resize grip
        NSColor.white.withAlphaComponent(0.55).setStroke()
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
}

// MARK: - Subtitle Overlay Controller

@MainActor
final class SubtitleOverlayController: ObservableObject, OverlayContentDelegate {
    @Published private(set) var isVisible: Bool = false

    private let preferences: AppPreferences
    private let client: LiveTranslatorClient
    var onRequestOpenStyleTab: (() -> Void)?

    private var panel: OverlayPanel?
    private var contentView: OverlayContentView?
    private var cancellables: Set<AnyCancellable> = []
    private var hideTimer: Timer?
    private var isHoveringOverlay: Bool = false
    private var lastDialogueSignature: String = ""
    private var lastVisualStyleSignature: String = ""
    private var wasAutoHideEnabled: Bool

    init(preferences: AppPreferences, client: LiveTranslatorClient) {
        self.preferences = preferences
        self.client = client
        self.wasAutoHideEnabled = preferences.autoHideWhenSilent
        self.lastVisualStyleSignature = currentVisualStyleSignature()
        self.lastDialogueSignature = currentDialogueSignature()
        bindState()
    }

    deinit {
        hideTimer?.invalidate()
    }

    func show() {
        ensurePanelCreated()
        applyPreferencesToPanel()
        refreshLines()
        lastVisualStyleSignature = currentVisualStyleSignature()
        lastDialogueSignature = currentDialogueSignature()
        cancelHideTimer()
        contentView?.isAutoHidden = false
        panel?.alphaValue = 1.0
        panel?.orderFrontRegardless()
        isVisible = true
        if preferences.autoHideWhenSilent && !hasActiveDialogue {
            scheduleHideTimer(delay: preferences.autoHideDelaySec)
        }
    }

    func hide() {
        cancelHideTimer()
        panel?.orderOut(nil)
        isVisible = false
    }

    func close() {
        cancelHideTimer()
        isVisible = false
        panel?.orderOut(nil)
        panel?.close()
        panel = nil
        contentView = nil
    }

    func toggle() {
        if isVisible {
            hide()
        } else {
            show()
        }
    }

    func resetPosition() {
        preferences.overlayFrame = nil
        let rect = defaultOverlayFrame()
        panel?.setFrame(rect, display: true)
    }

    private func ensurePanelCreated() {
        guard panel == nil else { return }
        let initialRect = resolvedInitialFrame()

        let createdPanel = OverlayPanel(
            contentRect: initialRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        createdPanel.isOpaque = false
        createdPanel.backgroundColor = .clear
        createdPanel.hasShadow = false
        createdPanel.isFloatingPanel = true
        createdPanel.hidesOnDeactivate = false
        createdPanel.becomesKeyOnlyIfNeeded = true
        createdPanel.isMovableByWindowBackground = false
        createdPanel.level = .statusBar
        createdPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        createdPanel.sharingType = preferences.hideFromScreenShare ? .none : .readOnly
        createdPanel.ignoresMouseEvents = preferences.clickThrough

        let view = OverlayContentView(
            frame: NSRect(origin: .zero, size: initialRect.size),
            preferences: preferences
        )
        view.autoresizingMask = [.width, .height]
        view.delegate = self
        createdPanel.contentView = view

        self.panel = createdPanel
        self.contentView = view
    }

    private func defaultOverlayFrame() -> NSRect {
        let visibleFrame = NSScreen.main?.visibleFrame
            ?? NSScreen.screens.first?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let width: CGFloat = min(780, max(360, visibleFrame.width * 0.65))
        let height: CGFloat = 145
        let x = visibleFrame.midX - width * 0.5
        let y = visibleFrame.minY + 56
        return NSRect(x: x, y: y, width: width, height: height)
    }

    private func resolvedInitialFrame() -> NSRect {
        guard let saved = preferences.overlayFrame else {
            return defaultOverlayFrame()
        }
        let screens = NSScreen.screens
        let intersectsAny = screens.contains { $0.visibleFrame.intersects(saved) }
        return intersectsAny ? saved : defaultOverlayFrame()
    }

    private func bindState() {
        preferences.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                DispatchQueue.main.async {
                    self?.handlePreferencesChanged()
                }
            }
            .store(in: &cancellables)

        Publishers.CombineLatest3(
            client.$transcripts,
            client.$interimSrc,
            client.$interimZh
        )
        .receive(on: DispatchQueue.main)
        .sink { [weak self] _, _, _ in
            self?.handleDialogueUpdated()
        }
        .store(in: &cancellables)
    }

    private var hasActiveDialogue: Bool {
        !client.interimSrc.isEmpty ||
            !client.interimZh.isEmpty ||
            (client.transcripts.last?.zh.isEmpty == true)
    }

    private var isDialogueEmpty: Bool {
        client.transcripts.isEmpty && client.interimSrc.isEmpty && client.interimZh.isEmpty
    }

    private func currentDialogueSignature() -> String {
        let last = client.transcripts.last
        return [
            String(client.transcripts.count),
            last?.id.uuidString ?? "",
            last?.src ?? "",
            last?.zh ?? "",
            client.interimSrc,
            client.interimZh,
        ].joined(separator: "\u{1F}")
    }

    private func currentVisualStyleSignature() -> String {
        [
            preferences.fontFamily,
            String(preferences.fontSize),
            preferences.fontWeight.rawValue,
            preferences.zhColorHex,
            preferences.srcColorHex,
            preferences.outlineColorHex,
            String(preferences.outlineWidth),
            preferences.backgroundColorHex,
            String(preferences.backgroundOpacity),
            String(preferences.maxVisibleLines),
            String(preferences.showSourceText),
        ].joined(separator: "|")
    }

    private func cancelHideTimer() {
        hideTimer?.invalidate()
        hideTimer = nil
    }

    private func scheduleHideTimer(delay: TimeInterval) {
        cancelHideTimer()
        let clampedDelay = max(0.2, delay)
        hideTimer = Timer.scheduledTimer(withTimeInterval: clampedDelay, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleHideTimerFired()
            }
        }
    }

    private func handleHideTimerFired() {
        hideTimer = nil
        guard preferences.autoHideWhenSilent, !hasActiveDialogue, !isHoveringOverlay else {
            return
        }
        contentView?.isAutoHidden = true
    }

    private func handleDialogueUpdated() {
        refreshLines()

        let sig = currentDialogueSignature()
        guard sig != lastDialogueSignature else { return }
        lastDialogueSignature = sig

        if isDialogueEmpty {
            cancelHideTimer()
            contentView?.isAutoHidden = preferences.autoHideWhenSilent
            return
        }

        cancelHideTimer()
        contentView?.isAutoHidden = false
        panel?.alphaValue = 1.0

        if !hasActiveDialogue && preferences.autoHideWhenSilent {
            scheduleHideTimer(delay: preferences.autoHideDelaySec)
        }
    }

    private func handlePreferencesChanged() {
        applyPreferencesToPanel()
        refreshLines()

        let autoHideEnabled = preferences.autoHideWhenSilent
        let toggledOn = autoHideEnabled && !wasAutoHideEnabled
        wasAutoHideEnabled = autoHideEnabled

        if !autoHideEnabled {
            cancelHideTimer()
            contentView?.isAutoHidden = false
            return
        }

        let styleSig = currentVisualStyleSignature()
        let styleChanged = (styleSig != lastVisualStyleSignature)
        if styleChanged {
            lastVisualStyleSignature = styleSig
        }

        if isVisible && styleChanged {
            cancelHideTimer()
            contentView?.isAutoHidden = false
            panel?.alphaValue = 1.0
            if !hasActiveDialogue && !isHoveringOverlay {
                scheduleHideTimer(delay: preferences.autoHideDelaySec)
            }
        } else if toggledOn && isVisible && !hasActiveDialogue && !isHoveringOverlay {
            scheduleHideTimer(delay: preferences.autoHideDelaySec)
        }
    }

    private func applyPreferencesToPanel() {
        if let panel {
            panel.ignoresMouseEvents = preferences.clickThrough
            panel.sharingType = preferences.hideFromScreenShare ? .none : .readOnly
        }
        if let view = contentView {
            let shortLabel = client.sourceLanguages
                .first(where: { $0.code == preferences.sourceLang })?.shortLabel
                ?? preferences.sourceLang.uppercased()
            view.sourceShortLabel = shortLabel
            view.refreshStyle()
        }
    }

    private func refreshLines() {
        guard let view = contentView else { return }
        view.lines = client.overlayLines(maxLines: preferences.maxVisibleLines)
    }

    // MARK: - OverlayContentDelegate

    func overlayDidChangeFontSize(_ newSize: Double) {
        preferences.fontSize = newSize
    }

    func overlayDidToggleSourceText() {
        preferences.showSourceText.toggle()
    }

    func overlayDidCycleOpacity() {
        let next = preferences.currentOpacityPreset.next
        preferences.applyOpacityPreset(next)
    }

    func overlayDidToggleClickThrough() {
        preferences.clickThrough.toggle()
    }

    func overlayDidRequestStyleTab() {
        onRequestOpenStyleTab?()
    }

    func overlayDidRequestClose() {
        hide()
    }

    func overlayDidUpdateFrame(_ frame: NSRect) {
        preferences.overlayFrame = frame
    }

    func overlayDidChangeHover(_ hovering: Bool) {
        isHoveringOverlay = hovering
        if hovering {
            cancelHideTimer()
        } else if preferences.autoHideWhenSilent && !hasActiveDialogue {
            let alreadyAutoHidden = contentView?.isAutoHidden ?? false
            let delay = (alreadyAutoHidden || isDialogueEmpty) ? 1.0 : preferences.autoHideDelaySec
            scheduleHideTimer(delay: delay)
        }
    }
}
