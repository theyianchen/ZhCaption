import AppKit
import AVFoundation
import AudioToolbox
import Combine
import CoreAudio
import Foundation
import os

// MARK: - Lock-Protected Audio Buffer Helpers

private final class AudioSampleAccumulator: @unchecked Sendable {
    static let targetSampleRate: Double = 16_000.0
    static let frameSamples: Int = 1024

    private let lock = NSLock()
    private var tapRing: [Float] = []
    private var micRing: [Float] = []
    private let maxMicBuffered = 16_000 // up to 1s safety cap

    var onFrame: ((Data, Float) -> Void)?

    func reset() {
        lock.lock()
        tapRing.removeAll(keepingCapacity: true)
        micRing.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    func pushMicSamples(_ samples: UnsafeBufferPointer<Float>, standaloneMicMode: Bool) {
        guard !samples.isEmpty else { return }
        var readyFrames: [(Data, Float)] = []

        lock.lock()
        if standaloneMicMode {
            tapRing.append(contentsOf: samples)
            readyFrames = drainReadyFramesLocked()
        } else {
            micRing.append(contentsOf: samples)
            if micRing.count > maxMicBuffered {
                micRing.removeFirst(micRing.count - maxMicBuffered)
            }
        }
        lock.unlock()

        for (data, rms) in readyFrames {
            onFrame?(data, rms)
        }
    }

    func pushTapSamples(_ samples: UnsafeBufferPointer<Float>, mixMicrophone: Bool) {
        guard !samples.isEmpty else { return }
        var readyFrames: [(Data, Float)] = []

        lock.lock()
        if mixMicrophone && !micRing.isEmpty {
            let count = samples.count
            let mixCount = min(count, micRing.count)
            for i in 0..<mixCount {
                let mixed = max(-1.0, min(1.0, samples[i] + micRing[i]))
                tapRing.append(mixed)
            }
            if mixCount > 0 {
                micRing.removeFirst(mixCount)
            }
            if mixCount < count {
                for i in mixCount..<count {
                    tapRing.append(samples[i])
                }
            }
        } else {
            tapRing.append(contentsOf: samples)
        }
        readyFrames = drainReadyFramesLocked()
        lock.unlock()

        for (data, rms) in readyFrames {
            onFrame?(data, rms)
        }
    }

    private func drainReadyFramesLocked() -> [(Data, Float)] {
        var out: [(Data, Float)] = []
        while tapRing.count >= Self.frameSamples {
            var data = Data(count: Self.frameSamples * MemoryLayout<Int16>.size)
            var sumSq: Double = 0
            data.withUnsafeMutableBytes { rawBuf in
                let int16Ptr = rawBuf.bindMemory(to: Int16.self)
                for i in 0..<Self.frameSamples {
                    let s = max(-1.0, min(0.999969482421875, tapRing[i]))
                    sumSq += Double(s * s)
                    let scaled = Int16((s * 32767.0).rounded())
                    int16Ptr[i] = scaled.littleEndian
                }
            }
            tapRing.removeFirst(Self.frameSamples)
            let rms = Float(sqrt(sumSq / Double(Self.frameSamples)))
            out.append((data, rms))
        }
        return out
    }
}

// MARK: - CoreAudio Property Helpers

private enum CoreAudioHelper {
    static func getProcessObjectIDs() -> [AudioObjectID] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
              size > 0
        else {
            return []
        }
        let count = Int(size) / MemoryLayout<AudioObjectID>.size
        var list = [AudioObjectID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &list) == noErr else {
            return []
        }
        return list
    }

    static func getProcessPID(_ objectID: AudioObjectID) -> pid_t? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyPID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var pid: pid_t = 0
        var size = UInt32(MemoryLayout<pid_t>.size)
        guard AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &pid) == noErr else {
            return nil
        }
        return pid
    }

    static func getProcessBundleID(_ objectID: AudioObjectID) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyBundleID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &cfStr) == noErr,
              let retained = cfStr?.takeRetainedValue()
        else {
            return nil
        }
        return retained as String
    }

    static func isProcessRunningOutput(_ objectID: AudioObjectID) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyIsRunningOutput,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var running: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        guard AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &running) == noErr else {
            return false
        }
        return running != 0
    }

    static func getDefaultOutputDeviceID() -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &deviceID) == noErr,
              deviceID != kAudioObjectUnknown
        else {
            return nil
        }
        return deviceID
    }

    static func getDeviceUID(_ deviceID: AudioDeviceID) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &cfStr) == noErr,
              let retained = cfStr?.takeRetainedValue()
        else {
            return nil
        }
        return retained as String
    }

    static func getTapUID(_ tapID: AudioObjectID) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(tapID, &addr, 0, nil, &size, &cfStr) == noErr,
              let retained = cfStr?.takeRetainedValue()
        else {
            return nil
        }
        return retained as String
    }

    static func getTapStreamFormat(_ tapID: AudioObjectID) -> AudioStreamBasicDescription? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioObjectGetPropertyData(tapID, &addr, 0, nil, &size, &asbd) == noErr else {
            return nil
        }
        return asbd
    }

    static func getDeviceInputStreamFormat(_ deviceID: AudioDeviceID) -> AudioStreamBasicDescription? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamFormat,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &asbd) == noErr else {
            return nil
        }
        return asbd
    }
}

// MARK: - Capture Errors

enum CaptureEngineError: LocalizedError {
    case unsupportedOS
    case noDefaultOutputDevice
    case noMatchingAudioProcess(String)
    case coreAudioError(String, OSStatus)
    case invalidAudioFormat

    var errorDescription: String? {
        switch self {
        case .unsupportedOS:
            return "CoreAudio Process Tap requires macOS 14.2 or later."
        case .noDefaultOutputDevice:
            return "No default audio output device is available."
        case .noMatchingAudioProcess(let name):
            return "No active audio process found for \(name). Start playing audio in that app first, or select System Audio."
        case .coreAudioError(let step, let status):
            return "CoreAudio \(step) failed (OSStatus \(status)). Check System Audio Recording permission in System Settings > Privacy & Security."
        case .invalidAudioFormat:
            return "Could not configure 16 kHz mono audio converter."
        }
    }
}

// MARK: - CoreAudio Capture Engine

@MainActor
final class CoreAudioCaptureEngine: ObservableObject {
    @Published private(set) var isCapturing: Bool = false
    @Published private(set) var availableProcesses: [AudioProcessInfo] = []
    @Published private(set) var rmsLevel: Float = 0.0
    @Published private(set) var errorMessage: String?

    var onAudioFrame: ((Data) -> Void)?

    private let accumulator = AudioSampleAccumulator()
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: AudioSampleAccumulator.targetSampleRate,
        channels: 1,
        interleaved: false
    )!

    private var activeSource: AudioSourceSelection = .systemAll
    private var activeLibraryMode: Bool = false
    private var activeMixMic: Bool = false

    // CoreAudio tap + aggregate state
    private var processTapID: AudioObjectID = kAudioObjectUnknown
    private var aggregateDeviceID: AudioDeviceID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private var activeTapDescriptionObj: AnyObject?
    private var defaultOutputListenerBlock: AudioObjectPropertyListenerBlock?
    private var deviceRebuildWorkItem: DispatchWorkItem?

    // Microphone capture via AVAudioEngine
    private var micEngine: AVAudioEngine?
    private var micConverter: AVAudioConverter?

    private var lastRmsUiUpdate: CFAbsoluteTime = 0

    init() {
        accumulator.onFrame = { [weak self] data, rms in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.isCapturing else { return }
                    let now = CFAbsoluteTimeGetCurrent()
                    if now - self.lastRmsUiUpdate >= 0.05 {
                        self.lastRmsUiUpdate = now
                        self.rmsLevel = rms
                    }
                    self.onAudioFrame?(data)
                }
            }
        }
        refreshProcesses()
    }

    deinit {
        // Ensure tap & audio device are never left alive if deallocated.
        if let ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            AudioDeviceStop(aggregateDeviceID, ioProcID)
            AudioDeviceDestroyIOProcID(aggregateDeviceID, ioProcID)
        }
        if aggregateDeviceID != kAudioObjectUnknown {
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
        }
        if #available(macOS 14.2, *), processTapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(processTapID)
        }
        micEngine?.stop()
    }

    // MARK: - Process Enumeration

    @discardableResult
    func refreshProcesses() -> [AudioProcessInfo] {
        let ownPID = ProcessInfo.processInfo.processIdentifier
        let runningApps = NSWorkspace.shared.runningApplications

        var regularAppsByBundle: [String: NSRunningApplication] = [:]
        var appsByPID: [pid_t: NSRunningApplication] = [:]
        for app in runningApps {
            appsByPID[app.processIdentifier] = app
            if let bid = app.bundleIdentifier, !bid.isEmpty {
                if app.activationPolicy == .regular || regularAppsByBundle[bid] == nil {
                    regularAppsByBundle[bid] = app
                }
            }
        }

        let sortedRegularBundleIDs = regularAppsByBundle.values
            .filter { $0.activationPolicy == .regular }
            .compactMap { $0.bundleIdentifier }
            .sorted { $0.count > $1.count }

        struct RawProc {
            let objectID: AudioObjectID
            let pid: pid_t
            let rootBundleID: String
            let displayName: String
            let icon: NSImage?
            let isRunningOutput: Bool
        }

        var grouped: [String: [RawProc]] = [:]

        for objID in CoreAudioHelper.getProcessObjectIDs() {
            guard let pid = CoreAudioHelper.getProcessPID(objID), pid != ownPID else { continue }
            let rawBundle = CoreAudioHelper.getProcessBundleID(objID) ?? ""
            let runningApp = appsByPID[pid]
            let isOutput = CoreAudioHelper.isProcessRunningOutput(objID)

            let candidateBundle = !rawBundle.isEmpty
                ? rawBundle
                : (runningApp?.bundleIdentifier ?? "")

            let rootBundle = resolveRootBundleID(
                candidateBundle,
                regularBundleIDs: sortedRegularBundleIDs,
                fallbackPID: pid
            )

            let parentApp = regularAppsByBundle[rootBundle] ?? runningApp
            let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: rootBundle)
            let name = parentApp?.localizedName
                ?? appURL.map { $0.deletingPathExtension().lastPathComponent }
                ?? displayNameFallback(bundleID: rootBundle, pid: pid)
            let icon = parentApp?.icon ?? appURL.map { NSWorkspace.shared.icon(forFile: $0.path) }

            grouped[rootBundle, default: []].append(
                RawProc(
                    objectID: objID,
                    pid: pid,
                    rootBundleID: rootBundle,
                    displayName: name,
                    icon: icon,
                    isRunningOutput: isOutput
                )
            )
        }

        let processes: [AudioProcessInfo] = grouped.compactMap { rootBundle, items in
            guard !items.isEmpty else { return nil }
            let bestName = items.first(where: { !$0.displayName.isEmpty })?.displayName ?? rootBundle
            let bestIcon = items.compactMap(\.icon).first
            return AudioProcessInfo(
                id: rootBundle,
                bundleID: rootBundle,
                name: bestName,
                objectIDs: items.map(\.objectID),
                pids: Array(Set(items.map(\.pid))).sorted(),
                isRunningOutput: items.contains(where: \.isRunningOutput),
                icon: bestIcon
            )
        }
        .sorted { lhs, rhs in
            if lhs.isRunningOutput != rhs.isRunningOutput {
                return lhs.isRunningOutput && !rhs.isRunningOutput
            }
            return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
        }

        availableProcesses = processes
        return processes
    }

    private func resolveRootBundleID(
        _ bundleID: String,
        regularBundleIDs: [String],
        fallbackPID: pid_t
    ) -> String {
        guard !bundleID.isEmpty else {
            return "pid.\(fallbackPID)"
        }

        for regular in regularBundleIDs {
            if bundleID == regular || bundleID.hasPrefix(regular + ".") {
                return regular
            }
        }

        let parts = bundleID.split(separator: ".").map(String.init)
        let helperMarkers: Set<String> = [
            "helper", "appkit", "webcontent", "networking", "gpu", "plugin", "xpc", "renderer"
        ]
        var kept: [String] = []
        for (idx, part) in parts.enumerated() {
            let lower = part.lowercased()
            if idx >= 2 && (helperMarkers.contains(lower) || lower.hasPrefix("helper") || lower.hasPrefix("appkit")) {
                break
            }
            kept.append(part)
        }
        return kept.isEmpty ? bundleID : kept.joined(separator: ".")
    }

    private func displayNameFallback(bundleID: String, pid: pid_t) -> String {
        if bundleID.hasPrefix("pid.") {
            return "Process \(pid)"
        }
        return bundleID.split(separator: ".").last.map(String.init) ?? bundleID
    }

    // MARK: - Capture Lifecycle

    func start(source: AudioSourceSelection, libraryMode: Bool, mixMic: Bool) throws {
        stop()

        errorMessage = nil
        activeSource = source
        activeLibraryMode = libraryMode
        activeMixMic = mixMic
        accumulator.reset()

        do {
            switch source {
            case .microphone:
                try startMicrophoneEngine(standalone: true)
            case .systemAll, .app:
                guard #available(macOS 14.2, *) else {
                    throw CaptureEngineError.unsupportedOS
                }
                try startCoreAudioTap(source: source, libraryMode: libraryMode)
                installDefaultOutputDeviceListener()
                if mixMic {
                    try startMicrophoneEngine(standalone: false)
                }
            }
            isCapturing = true
        } catch {
            stop()
            errorMessage = error.localizedDescription
            throw error
        }
    }

    func stop() {
        deviceRebuildWorkItem?.cancel()
        deviceRebuildWorkItem = nil
        removeDefaultOutputDeviceListener()

        stopMicrophoneEngine()
        tearDownCoreAudioTap()
        accumulator.reset()

        isCapturing = false
        rmsLevel = 0.0
    }

    func setLibraryMode(_ enabled: Bool) {
        activeLibraryMode = enabled
        guard isCapturing else { return }
        switch activeSource {
        case .microphone:
            return
        case .systemAll, .app:
            guard #available(macOS 14.2, *) else { return }
            if processTapID != kAudioObjectUnknown,
               let tapDesc = activeTapDescriptionObj as? CATapDescription {
                tapDesc.muteBehavior = enabled ? .mutedWhenTapped : .unmuted
                var addr = AudioObjectPropertyAddress(
                    mSelector: kAudioTapPropertyDescription,
                    mScope: kAudioObjectPropertyScopeGlobal,
                    mElement: kAudioObjectPropertyElementMain
                )
                var rawPtr = Unmanaged.passUnretained(tapDesc).toOpaque()
                let status = AudioObjectSetPropertyData(
                    processTapID,
                    &addr,
                    0,
                    nil,
                    UInt32(MemoryLayout<UnsafeRawPointer>.size),
                    &rawPtr
                )
                if status == noErr {
                    return
                }
            }
            // Fallback: rebuild tap cleanly with the new mute behavior
            do {
                try start(source: activeSource, libraryMode: enabled, mixMic: activeMixMic)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    func setMixMicrophone(_ enabled: Bool) {
        activeMixMic = enabled
        guard isCapturing else { return }
        if case .microphone = activeSource {
            return
        }
        if enabled {
            if micEngine == nil {
                do {
                    try startMicrophoneEngine(standalone: false)
                } catch {
                    errorMessage = error.localizedDescription
                }
            }
        } else {
            stopMicrophoneEngine()
        }
    }

    // MARK: - CoreAudio Process Tap + Aggregate Device

    @available(macOS 14.2, *)
    private func startCoreAudioTap(source: AudioSourceSelection, libraryMode: Bool) throws {
        guard let outputDeviceID = CoreAudioHelper.getDefaultOutputDeviceID(),
              let outputUID = CoreAudioHelper.getDeviceUID(outputDeviceID)
        else {
            throw CaptureEngineError.noDefaultOutputDevice
        }

        let ownPID = ProcessInfo.processInfo.processIdentifier
        let tapDesc: CATapDescription

        switch source {
        case .systemAll:
            let ownObjectIDs = CoreAudioHelper.getProcessObjectIDs().filter {
                CoreAudioHelper.getProcessPID($0) == ownPID
            }
            tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: ownObjectIDs)
        case .app(let bundleID, let name):
            let fresh = refreshProcesses()
            guard let matched = fresh.first(where: { $0.bundleID == bundleID }),
                  !matched.objectIDs.isEmpty
            else {
                throw CaptureEngineError.noMatchingAudioProcess(name)
            }
            tapDesc = CATapDescription(stereoMixdownOfProcesses: matched.objectIDs)
        case .microphone:
            return
        }

        tapDesc.name = "LiveTranslatorTap"
        tapDesc.isPrivate = true
        tapDesc.muteBehavior = libraryMode ? .mutedWhenTapped : .unmuted

        var tapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDesc, &tapID)
        guard tapStatus == noErr, tapID != kAudioObjectUnknown else {
            throw CaptureEngineError.coreAudioError("AudioHardwareCreateProcessTap", tapStatus)
        }
        self.processTapID = tapID
        self.activeTapDescriptionObj = tapDesc

        let tapUID = CoreAudioHelper.getTapUID(tapID) ?? tapDesc.uuid.uuidString
        let aggUID = "com.jplivetranslator.aggregate.\(UUID().uuidString)"
        let aggregateDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "LiveTranslatorAggregate",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [
                [kAudioSubDeviceUIDKey: outputUID]
            ],
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: true,
                ]
            ],
        ]

        var aggID: AudioDeviceID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggregateDesc as CFDictionary, &aggID)
        guard aggStatus == noErr, aggID != kAudioObjectUnknown else {
            tearDownCoreAudioTap()
            throw CaptureEngineError.coreAudioError("AudioHardwareCreateAggregateDevice", aggStatus)
        }
        self.aggregateDeviceID = aggID

        guard var inputASBD = CoreAudioHelper.getDeviceInputStreamFormat(aggID)
            ?? CoreAudioHelper.getTapStreamFormat(tapID),
              let inputFormat = AVAudioFormat(streamDescription: &inputASBD),
              let converter = AVAudioConverter(from: inputFormat, to: targetFormat)
        else {
            tearDownCoreAudioTap()
            throw CaptureEngineError.invalidAudioFormat
        }

        let accum = self.accumulator
        let outFormat = self.targetFormat
        let mixMic = self.activeMixMic

        var createdIOProcID: AudioDeviceIOProcID?
        let ioCreateStatus = AudioDeviceCreateIOProcIDWithBlock(&createdIOProcID, aggID, nil) {
            _, inInputData, _, _, _ in
            Self.handleTapAudioBufferList(
                inInputData,
                inputFormat: inputFormat,
                outputFormat: outFormat,
                converter: converter,
                accumulator: accum,
                mixMic: mixMic
            )
        }

        guard ioCreateStatus == noErr, let createdIOProcID else {
            tearDownCoreAudioTap()
            throw CaptureEngineError.coreAudioError("AudioDeviceCreateIOProcIDWithBlock", ioCreateStatus)
        }
        self.ioProcID = createdIOProcID

        let startStatus = AudioDeviceStart(aggID, createdIOProcID)
        guard startStatus == noErr else {
            tearDownCoreAudioTap()
            throw CaptureEngineError.coreAudioError("AudioDeviceStart", startStatus)
        }
    }

    private static func handleTapAudioBufferList(
        _ inputBufferListPtr: UnsafePointer<AudioBufferList>,
        inputFormat: AVAudioFormat,
        outputFormat: AVAudioFormat,
        converter: AVAudioConverter,
        accumulator: AudioSampleAccumulator,
        mixMic: Bool
    ) {
        let abl = inputBufferListPtr.pointee
        guard abl.mNumberBuffers > 0 else { return }

        let bytesPerFrame = max(1, Int(inputFormat.streamDescription.pointee.mBytesPerFrame))
        let firstByteSize = Int(abl.mBuffers.mDataByteSize)
        guard firstByteSize > 0 else { return }
        let frameCount = AVAudioFrameCount(firstByteSize / bytesPerFrame)
        guard frameCount > 0,
              let inputBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCount)
        else {
            return
        }
        inputBuffer.frameLength = frameCount

        let srcBuffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputBufferListPtr))
        let dstBuffers = UnsafeMutableAudioBufferListPointer(inputBuffer.mutableAudioBufferList)
        let copyCount = min(srcBuffers.count, dstBuffers.count)
        for i in 0..<copyCount {
            guard let srcData = srcBuffers[i].mData,
                  let dstData = dstBuffers[i].mData
            else { continue }
            let bytes = min(Int(srcBuffers[i].mDataByteSize), Int(dstBuffers[i].mDataByteSize))
            memcpy(dstData, srcData, bytes)
            dstBuffers[i].mDataByteSize = UInt32(bytes)
        }

        let ratio = outputFormat.sampleRate / max(1.0, inputFormat.sampleRate)
        let outCapacity = max(64, AVAudioFrameCount(ceil(Double(frameCount) * ratio)) + 32)
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: outCapacity) else {
            return
        }

        var didProvideInput = false
        var convError: NSError?
        let status = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if didProvideInput {
                outStatus.pointee = .noDataNow
                return nil
            }
            didProvideInput = true
            outStatus.pointee = .haveData
            return inputBuffer
        }

        if status == .error || convError != nil {
            return
        }

        let outFrames = Int(outBuffer.frameLength)
        guard outFrames > 0, let channelData = outBuffer.floatChannelData?[0] else { return }
        let ptr = UnsafeBufferPointer(start: channelData, count: outFrames)
        accumulator.pushTapSamples(ptr, mixMicrophone: mixMic)
    }

    private func tearDownCoreAudioTap() {
        if let ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            AudioDeviceStop(aggregateDeviceID, ioProcID)
            AudioDeviceDestroyIOProcID(aggregateDeviceID, ioProcID)
        }
        ioProcID = nil

        if aggregateDeviceID != kAudioObjectUnknown {
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = kAudioObjectUnknown
        }

        if #available(macOS 14.2, *), processTapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(processTapID)
            processTapID = kAudioObjectUnknown
        }
        activeTapDescriptionObj = nil
    }

    // MARK: - Default Output Device Hot-Swap Listener

    private func installDefaultOutputDeviceListener() {
        removeDefaultOutputDeviceListener()
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    self?.scheduleTapRebuildForOutputDeviceChange()
                }
            }
        }
        defaultOutputListenerBlock = block
        AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            DispatchQueue.main,
            block
        )
    }

    private func removeDefaultOutputDeviceListener() {
        guard let block = defaultOutputListenerBlock else { return }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        AudioObjectRemovePropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            DispatchQueue.main,
            block
        )
        defaultOutputListenerBlock = nil
    }

    private func scheduleTapRebuildForOutputDeviceChange() {
        guard isCapturing else { return }
        if case .microphone = activeSource { return }
        deviceRebuildWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.isCapturing else { return }
                do {
                    try self.start(
                        source: self.activeSource,
                        libraryMode: self.activeLibraryMode,
                        mixMic: self.activeMixMic
                    )
                } catch {
                    self.errorMessage = error.localizedDescription
                }
            }
        }
        deviceRebuildWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: work)
    }

    // MARK: - AVAudioEngine Microphone Capture

    private func startMicrophoneEngine(standalone: Bool) throws {
        stopMicrophoneEngine()

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0,
              let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
        else {
            throw CaptureEngineError.invalidAudioFormat
        }

        self.micConverter = converter
        let accum = self.accumulator
        let outFormat = self.targetFormat

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
            let ratio = outFormat.sampleRate / max(1.0, hwFormat.sampleRate)
            let outCap = max(64, AVAudioFrameCount(ceil(Double(buffer.frameLength) * ratio)) + 32)
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCap) else {
                return
            }

            var provided = false
            var convErr: NSError?
            let status = converter.convert(to: outBuf, error: &convErr) { _, outStatus in
                if provided {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                provided = true
                outStatus.pointee = .haveData
                return buffer
            }
            if status == .error || convErr != nil { return }
            let count = Int(outBuf.frameLength)
            guard count > 0, let ptr = outBuf.floatChannelData?[0] else { return }
            accum.pushMicSamples(UnsafeBufferPointer(start: ptr, count: count), standaloneMicMode: standalone)
        }

        engine.prepare()
        try engine.start()
        self.micEngine = engine
    }

    private func stopMicrophoneEngine() {
        if let engine = micEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        micEngine = nil
        micConverter = nil
    }
}
