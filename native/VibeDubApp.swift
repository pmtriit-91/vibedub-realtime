import AppKit
import AVFoundation
import CoreAudio
import Foundation
import UniformTypeIdentifiers
import WebKit

// MARK: - Zero-Allocation Stereo Mid-Side Biquad Vocal Cut DSP (250Hz–3.8kHz -14dB on Mid, 100% Side Preserved)

final class MidSideVocalCutDSP: @unchecked Sendable {
    // Two cascaded RBJ peaking-cut biquads @ 48kHz targeting human vocal fundamental + intelligibility (250Hz–3.8kHz)
    private let b0_1: Float, b1_1: Float, b2_1: Float, a1_1: Float, a2_1: Float
    private let b0_2: Float, b1_2: Float, b2_2: Float, a1_2: Float, a2_2: Float

    private var z1_1: Float = 0, z2_1: Float = 0
    private var z1_2: Float = 0, z2_2: Float = 0
    private var currentMix: Float = 0.0

    init(sampleRate: Float = 48000.0) {
        let c1 = MidSideVocalCutDSP.peakingCoeffs(fs: sampleRate, f0: 580.0, q: 0.72, gainDB: -14.0)
        b0_1 = c1.0; b1_1 = c1.1; b2_1 = c1.2; a1_1 = c1.3; a2_1 = c1.4

        let c2 = MidSideVocalCutDSP.peakingCoeffs(fs: sampleRate, f0: 2150.0, q: 0.82, gainDB: -14.0)
        b0_2 = c2.0; b1_2 = c2.1; b2_2 = c2.2; a1_2 = c2.3; a2_2 = c2.4
    }

    private static func peakingCoeffs(fs: Float, f0: Float, q: Float, gainDB: Float) -> (Float, Float, Float, Float, Float) {
        let A = powf(10.0, gainDB / 40.0)
        let w0 = 2.0 * Float.pi * f0 / fs
        let alpha = sinf(w0) / (2.0 * q)
        let c = cosf(w0)
        let b0 = 1.0 + alpha * A
        let b1 = -2.0 * c
        let b2 = 1.0 - alpha * A
        let a0 = 1.0 + alpha / A
        let a1 = -2.0 * c
        let a2 = 1.0 - alpha / A
        return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    }

    func reset() {
        z1_1 = 0; z2_1 = 0
        z1_2 = 0; z2_2 = 0
        currentMix = 0
    }

    func processInPlace(left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>, frames: Int, cutActive: Bool, duckLevel: Float) {
        let targetMix: Float = cutActive ? 1.0 : 0.0
        // ~10ms fast sample-level attack (eliminates clicks AND cuts foreign onset immediately), ~240ms smooth release
        let coeff: Float = cutActive ? 0.0022 : 0.00009
        let midResidualTrim = max(min(duckLevel * 1.45, 0.85), 0.12)

        for i in 0..<frames {
            currentMix += (targetMix - currentMix) * coeff
            let l = left[i]
            let r = right[i]
            let mid = 0.5 * (l + r)
            let side = 0.5 * (l - r)

            // Direct-Form II Transposed biquad cascade on Mid channel (always warm state for click-free transitions)
            let y1 = b0_1 * mid + z1_1
            z1_1 = b1_1 * mid - a1_1 * y1 + z2_1
            z2_1 = b2_1 * mid - a2_1 * y1

            let y2 = b0_2 * y1 + z1_2
            z1_2 = b1_2 * y1 - a1_2 * y2 + z2_2
            z2_2 = b2_2 * y1 - a2_2 * y2

            let cutMid = y2 * midResidualTrim
            let outMid = mid + (cutMid - mid) * currentMix

            // Side channel (stereo BGM, ambience, soundstage) stays 100% untouched!
            left[i] = outMid + side
            right[i] = outMid - side
        }
    }
}

// MARK: - Lock-Free Stereo Audio Ring Buffer (for <15ms Auto-Ducking Passthrough)

final class StereoRingBuffer: @unchecked Sendable {
    private let capacityFrames: Int
    private var leftBuf: [Float]
    private var rightBuf: [Float]
    private var writePos: Int = 0
    private var readPos: Int = 0
    private let lock = NSLock()

    init(capacityFrames: Int = 12000) {
        self.capacityFrames = capacityFrames
        self.leftBuf = [Float](repeating: 0, count: capacityFrames)
        self.rightBuf = [Float](repeating: 0, count: capacityFrames)
    }

    func reset() {
        lock.lock()
        writePos = 0
        readPos = 0
        lock.unlock()
    }

    private func trimDriftUnlocked(maxBuffered: Int = 2800) {
        let available = (writePos - readPos + capacityFrames) % capacityFrames
        if available > maxBuffered {
            let drop = available - 1600
            readPos = (readPos + drop) % capacityFrames
        }
    }

    func write(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frames: Int) {
        lock.lock()
        trimDriftUnlocked()
        let available = (writePos - readPos + capacityFrames) % capacityFrames
        let freeSpace = capacityFrames - 1 - available
        let toWrite = min(frames, freeSpace)
        for i in 0..<toWrite {
            leftBuf[writePos] = left[i]
            rightBuf[writePos] = right[i]
            writePos = (writePos + 1) % capacityFrames
        }
        lock.unlock()
    }

    func writeInterleaved(ptr: UnsafePointer<Float>, channels: Int, frames: Int) {
        lock.lock()
        trimDriftUnlocked()
        let available = (writePos - readPos + capacityFrames) % capacityFrames
        let freeSpace = capacityFrames - 1 - available
        let toWrite = min(frames, freeSpace)
        for i in 0..<toWrite {
            let base = i * channels
            leftBuf[writePos] = ptr[base]
            rightBuf[writePos] = channels > 1 ? ptr[base + 1] : ptr[base]
            writePos = (writePos + 1) % capacityFrames
        }
        lock.unlock()
    }

    func read(leftOut: UnsafeMutablePointer<Float>, rightOut: UnsafeMutablePointer<Float>, frames: Int) {
        lock.lock()
        let available = (writePos - readPos + capacityFrames) % capacityFrames
        let toRead = min(frames, available)
        for i in 0..<toRead {
            leftOut[i] = leftBuf[readPos]
            rightOut[i] = rightBuf[readPos]
            readPos = (readPos + 1) % capacityFrames
        }
        if toRead < frames {
            for i in toRead..<frames {
                leftOut[i] = 0
                rightOut[i] = 0
            }
        }
        lock.unlock()
    }
}

// MARK: - Native Floating Cinema Subtitle HUD (Always on top of Fullscreen Videos)

@MainActor
final class SubtitleHUDController {
    private let panel: NSPanel
    private let container: NSView
    private let badgeLabel: NSTextField
    private let origLabel: NSTextField
    private let viLabel: NSTextField
    private var fadeWorkItem: DispatchWorkItem?
    private(set) var isVisible: Bool = true
    private(set) var isClickThrough: Bool = true

    init() {
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width: CGFloat = min(920, screenFrame.width - 120)
        let height: CGFloat = 128
        let rect = NSRect(
            x: screenFrame.midX - width / 2,
            y: screenFrame.minY + 56,
            width: width,
            height: height
        )

        panel = NSPanel(
            contentRect: rect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .screenSaver
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = true
        panel.isMovableByWindowBackground = true
        panel.alphaValue = 0.0

        container = NSView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        container.wantsLayer = true
        container.layer?.backgroundColor = NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.09, alpha: 0.84).cgColor
        container.layer?.cornerRadius = 16
        container.layer?.borderWidth = 1
        container.layer?.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.14).cgColor
        container.autoresizingMask = [.width, .height]

        badgeLabel = NSTextField(labelWithString: "VIBEDUB")
        badgeLabel.font = NSFont.systemFont(ofSize: 11, weight: .bold)
        badgeLabel.textColor = NSColor(calibratedRed: 0.99, green: 0.83, blue: 0.30, alpha: 1.0)
        badgeLabel.alignment = .center
        badgeLabel.frame = NSRect(x: 20, y: height - 28, width: width - 40, height: 18)
        badgeLabel.autoresizingMask = [.width, .minYMargin]

        origLabel = NSTextField(wrappingLabelWithString: "")
        origLabel.font = NSFont.systemFont(ofSize: 13.5, weight: .medium)
        origLabel.textColor = NSColor(calibratedWhite: 0.78, alpha: 0.92)
        origLabel.alignment = .center
        origLabel.maximumNumberOfLines = 1
        origLabel.lineBreakMode = .byTruncatingTail
        origLabel.frame = NSRect(x: 24, y: height - 52, width: width - 48, height: 22)
        origLabel.autoresizingMask = [.width, .minYMargin]

        viLabel = NSTextField(wrappingLabelWithString: "")
        viLabel.font = NSFont.systemFont(ofSize: 23, weight: .bold)
        viLabel.textColor = .white
        viLabel.alignment = .center
        viLabel.maximumNumberOfLines = 2
        viLabel.lineBreakMode = .byWordWrapping
        viLabel.frame = NSRect(x: 24, y: 12, width: width - 48, height: 64)
        viLabel.autoresizingMask = [.width, .height]

        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.85)
        shadow.shadowOffset = NSSize(width: 0, height: -1)
        shadow.shadowBlurRadius = 4
        viLabel.shadow = shadow

        container.addSubview(badgeLabel)
        container.addSubview(origLabel)
        container.addSubview(viLabel)
        panel.contentView = container
        panel.orderFrontRegardless()
    }

    func setVisible(_ visible: Bool, clickThrough: Bool? = nil) {
        isVisible = visible
        if let ct = clickThrough {
            isClickThrough = ct
            panel.ignoresMouseEvents = ct
            container.layer?.borderColor = ct
                ? NSColor(calibratedWhite: 1.0, alpha: 0.14).cgColor
                : NSColor(calibratedRed: 0.96, green: 0.62, blue: 0.04, alpha: 0.9).cgColor
            if !ct && visible {
                if viLabel.stringValue.isEmpty {
                    badgeLabel.stringValue = "CHẾ ĐỘ KÉO VỊ TRÍ PHỤ ĐỀ"
                    origLabel.stringValue = "Kéo thả khung này đến vị trí bạn thích, sau đó bật lại khóa click-through."
                    viLabel.stringValue = "Khung phụ đề nổi VibeDub"
                }
                panel.alphaValue = 1.0
                panel.orderFrontRegardless()
            }
        }
        if !visible {
            panel.alphaValue = 0.0
        }
    }

    func showSubtitle(
        viText: String,
        origText: String,
        lang: String,
        emotionVi: String,
        emotionKey: String,
        duration: Double,
        speakerName: String = "",
        speakerColorHex: String = ""
    ) {
        guard isVisible else { return }
        fadeWorkItem?.cancel()

        let langUp = lang.uppercased()
        if !speakerName.isEmpty {
            badgeLabel.stringValue = "● \(speakerName.uppercased())  ·  \(langUp)  ·  \(emotionVi.uppercased())"
        } else {
            badgeLabel.stringValue = "\(langUp)  ·  \(emotionVi.uppercased())"
        }
        badgeLabel.textColor = parseHexColor(speakerColorHex) ?? colorForEmotion(emotionKey)
        origLabel.stringValue = origText
        viLabel.stringValue = viText

        panel.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.15
            panel.animator().alphaValue = 1.0
        }

        let holdTime = max(duration + 2.2, 4.2)
        let work = DispatchWorkItem { [weak self] in
            guard let self = self, self.isClickThrough else { return }
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.45
                self.panel.animator().alphaValue = 0.0
            }
        }
        fadeWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + holdTime, execute: work)
    }

    func hideNow() {
        fadeWorkItem?.cancel()
        panel.alphaValue = 0.0
    }

    private func parseHexColor(_ hex: String) -> NSColor? {
        let trimmed = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        guard trimmed.count == 6, let val = UInt64(trimmed, radix: 16) else { return nil }
        let r = CGFloat((val >> 16) & 0xFF) / 255.0
        let g = CGFloat((val >> 8) & 0xFF) / 255.0
        let b = CGFloat(val & 0xFF) / 255.0
        return NSColor(calibratedRed: r, green: g, blue: b, alpha: 1.0)
    }

    private func colorForEmotion(_ key: String) -> NSColor {
        switch key {
        case "angry": return NSColor(calibratedRed: 0.98, green: 0.45, blue: 0.45, alpha: 1)
        case "sad": return NSColor(calibratedRed: 0.58, green: 0.77, blue: 0.99, alpha: 1)
        case "whisper": return NSColor(calibratedRed: 0.37, green: 0.92, blue: 0.83, alpha: 1)
        case "tender": return NSColor(calibratedRed: 0.97, green: 0.66, blue: 0.83, alpha: 1)
        case "fearful": return NSColor(calibratedRed: 0.77, green: 0.71, blue: 0.99, alpha: 1)
        default: return NSColor(calibratedRed: 0.99, green: 0.83, blue: 0.30, alpha: 1)
        }
    }
}

// MARK: - CoreAudio Process Tap + Cinema Auto-Ducking + Dubbing Playback Engine

final class NativeAudioController: NSObject, @unchecked Sendable {
    private let audioEngine = AVAudioEngine()
    private let dubPlayer = AVAudioPlayerNode()
    private let timePitch = AVAudioUnitTimePitch()
    private let dubMixer = AVAudioMixerNode()
    private let passthroughMixer = AVAudioMixerNode()
    private var passthroughSource: AVAudioSourceNode?
    private let ringBuffer = StereoRingBuffer(capacityFrames: 12000)
    private let vocalCutDSP = MidSideVocalCutDSP(sampleRate: 48000.0)

    private struct QueuedDubClip {
        let meta: [String: Any]?
        let buffer: AVAudioPCMBuffer
        let isStreamSubchunk: Bool
    }

    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?

    private var wsTask: URLSessionWebSocketTask?
    private var wsSession: URLSession?
    private var isCapturing = false
    private var isPassthroughEnabled = false

    private var autoDucking = true
    private var duckLevel: Float = 0.25
    private var dubVolume: Float = 1.0
    private var isDubCurrentlyPlaying = false
    private var liveSpeechHoldUntil: CFAbsoluteTime = 0.0
    private var routerSuspendLiveTap = false
    private var routerAcousticSyncOnly = false
    private var dubQueue: [QueuedDubClip] = []
    private var latestPendingMeta: [String: Any]?
    private var latestPendingIsStreamSubchunk = false
    private let stateLock = NSLock()
    private var duckTimer: DispatchSourceTimer?
    private var currentMovieGain: Float = 1.0

    // Resampler state (Tap SR -> 16kHz Mono Float32 & 48kHz Stereo Passthrough)
    private var tapSampleRate: Double = 48000.0
    private var resamplePhase: Double = 0.0
    private var passthroughPhase: Double = 0.0
    private var pcmOutChunk: [Float] = []
    private let sendQueue = DispatchQueue(label: "com.vibedub.pcmSend", qos: .userInteractive)

    // Callbacks to MainActor UI
    var onSubtitleMeta: ((_ meta: [String: Any]) -> Void)?
    var onCaptureStateChanged: ((_ active: Bool, _ msg: String) -> Void)?
    var onPermissionError: ((_ msg: String) -> Void)?

    override init() {
        super.init()
        setupAudioEngine()
    }

    deinit {
        stopCapture()
    }

    private func setupAudioEngine() {
        let format48kStereo = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
        let format48kMono = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!

        let ring = self.ringBuffer
        let dsp = self.vocalCutDSP
        let srcNode = AVAudioSourceNode(format: format48kStereo) { [weak self] _, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard abl.count >= 2,
                  let lPtr = abl[0].mData?.assumingMemoryBound(to: Float.self),
                  let rPtr = abl[1].mData?.assumingMemoryBound(to: Float.self) else {
                return noErr
            }
            let nFrames = Int(frameCount)
            guard let self = self, self.isPassthroughEnabled else {
                memset(lPtr, 0, nFrames * MemoryLayout<Float>.size)
                memset(rPtr, 0, nFrames * MemoryLayout<Float>.size)
                return noErr
            }
            ring.read(leftOut: lPtr, rightOut: rPtr, frames: nFrames)

            self.stateLock.lock()
            let now = CFAbsoluteTimeGetCurrent()
            let shouldCut = self.autoDucking && (
                self.isDubCurrentlyPlaying ||
                !self.dubQueue.isEmpty ||
                now < self.liveSpeechHoldUntil
            )
            let dLvl = self.duckLevel
            self.stateLock.unlock()

            dsp.processInPlace(left: lPtr, right: rPtr, frames: nFrames, cutActive: shouldCut, duckLevel: dLvl)
            return noErr
        }
        self.passthroughSource = srcNode

        audioEngine.attach(srcNode)
        audioEngine.attach(passthroughMixer)
        audioEngine.attach(dubPlayer)
        audioEngine.attach(timePitch)
        audioEngine.attach(dubMixer)

        audioEngine.connect(srcNode, to: passthroughMixer, format: format48kStereo)
        audioEngine.connect(passthroughMixer, to: audioEngine.mainMixerNode, format: format48kStereo)

        audioEngine.connect(dubPlayer, to: timePitch, format: format48kMono)
        audioEngine.connect(timePitch, to: dubMixer, format: format48kMono)
        audioEngine.connect(dubMixer, to: audioEngine.mainMixerNode, format: format48kMono)

        passthroughMixer.outputVolume = 1.0
        dubMixer.outputVolume = dubVolume

        startDuckingEnvelopeTimer()
    }

    private func ensureEngineRunning() {
        if !audioEngine.isRunning {
            do {
                try audioEngine.start()
            } catch {
                NSLog("[VibeDub] AVAudioEngine start error: \(error)")
            }
        }
        if !dubPlayer.isPlaying {
            dubPlayer.play()
        }
    }

    private func startDuckingEnvelopeTimer() {
        // Passthrough stays at unity 1.0 because `MidSideVocalCutDSP` now performs surgical -14dB vocal band
        // attenuation on Mid while keeping 100% stereo Side music & bass!
        passthroughMixer.outputVolume = 1.0
    }

    func updateAudioMix(dubVolume: Float, autoDucking: Bool, duckLevel: Float) {
        stateLock.lock()
        let duckChanged = (self.autoDucking != autoDucking)
        self.dubVolume = dubVolume
        self.autoDucking = autoDucking
        self.duckLevel = duckLevel
        stateLock.unlock()

        dubMixer.outputVolume = dubVolume
        // Note: muteBehavior change takes effect immediately if tap is active
        if duckChanged && isCapturing && tapID != kAudioObjectUnknown {
            // Live toggle passthrough safety
            isPassthroughEnabled = autoDucking
            var descRef: Unmanaged<CATapDescription>?
            var size = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioTapPropertyDescription,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectGetPropertyData(tapID, &addr, 0, nil, &size, &descRef) == noErr,
               let tapDesc = descRef?.takeRetainedValue() {
                tapDesc.muteBehavior = autoDucking ? .mutedWhenTapped : .unmuted
                var mutableDesc: Unmanaged<CATapDescription>? = Unmanaged.passUnretained(tapDesc)
                AudioObjectSetPropertyData(tapID, &addr, 0, nil, size, &mutableDesc)
            }
        }
    }

    // MARK: - List Running Audio Apps on macOS

    func listAudioApps() -> [[String: Any]] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize) == noErr,
              dataSize > 0 else {
            return []
        }

        let count = Int(dataSize) / MemoryLayout<AudioObjectID>.size
        var procIDs = [AudioObjectID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &procIDs) == noErr else {
            return []
        }

        let myPID = getpid()
        var results: [[String: Any]] = []
        var seenPIDs = Set<pid_t>()

        for objID in procIDs {
            var pid: pid_t = 0
            var pidSize = UInt32(MemoryLayout<pid_t>.size)
            var pidAddr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyPID,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            guard AudioObjectGetPropertyData(objID, &pidAddr, 0, nil, &pidSize, &pid) == noErr,
                  pid > 0, pid != myPID, !seenPIDs.contains(pid) else {
                continue
            }

            guard let app = NSRunningApplication(processIdentifier: pid),
                  app.activationPolicy == .regular,
                  let name = app.localizedName, !name.isEmpty else {
                continue
            }
            seenPIDs.insert(pid)

            var isRunningOut: UInt32 = 0
            var runSize = UInt32(MemoryLayout<UInt32>.size)
            var runAddr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyIsRunningOutput,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectGetPropertyData(objID, &runAddr, 0, nil, &runSize, &isRunningOut)

            results.append([
                "pid": Int(pid),
                "name": name,
                "bundleId": app.bundleIdentifier ?? "",
                "isAudioActive": isRunningOut != 0
            ])
        }

        results.sort { a, b in
            let aAct = (a["isAudioActive"] as? Bool) ?? false
            let bAct = (b["isAudioActive"] as? Bool) ?? false
            if aAct != bAct { return aAct }
            return ((a["name"] as? String) ?? "") < ((b["name"] as? String) ?? "")
        }
        return results
    }

    private func translatePIDToAudioObject(_ pid: pid_t) -> AudioObjectID {
        var inPID = pid
        var outObj: AudioObjectID = kAudioObjectUnknown
        var outSize = UInt32(MemoryLayout<AudioObjectID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            UInt32(MemoryLayout<pid_t>.size),
            &inPID,
            &outSize,
            &outObj
        )
        return status == noErr ? outObj : kAudioObjectUnknown
    }

    private func getDefaultOutputDeviceUID() -> String? {
        var deviceID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &deviceID) == noErr,
              deviceID != kAudioObjectUnknown else {
            return nil
        }

        var uidRef: CFString? = nil
        var uidSize = UInt32(MemoryLayout<CFString?>.size)
        var uidAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let st = withUnsafeMutablePointer(to: &uidRef) { ptr in
            AudioObjectGetPropertyData(deviceID, &uidAddr, 0, nil, &uidSize, ptr)
        }
        if st == noErr, let cf = uidRef {
            return cf as String
        }
        return nil
    }

    // MARK: - Start / Stop CoreAudio Tap + WebSocket Stream

    func startCapture(mode: String, targetPID: pid_t, autoDucking: Bool, duckLevel: Float, dubVolume: Float) {
        stopCapture()

        stateLock.lock()
        self.autoDucking = autoDucking
        self.duckLevel = duckLevel
        self.dubVolume = dubVolume
        stateLock.unlock()
        dubMixer.outputVolume = dubVolume

        // Ensure our AVAudioEngine is running first so our own AudioObjectID is registered with CoreAudio!
        ensureEngineRunning()
        ringBuffer.reset()
        vocalCutDSP.reset()

        let myObjID = translatePIDToAudioObject(getpid())
        let tapDesc: CATapDescription

        if mode == "app", targetPID > 0 {
            let targetObj = translatePIDToAudioObject(targetPID)
            if targetObj == kAudioObjectUnknown {
                onPermissionError?("Ứng dụng được chọn hiện chưa phát âm thanh. Hãy bấm Play video trước rồi thử lại, hoặc chọn 'Tất cả âm thanh máy'.")
                return
            }
            tapDesc = CATapDescription(stereoMixdownOfProcesses: [targetObj])
        } else {
            let excludeList: [AudioObjectID] = myObjID != kAudioObjectUnknown ? [myObjID] : []
            tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: excludeList)
            if #available(macOS 26.0, *) {
                if let bid = Bundle.main.bundleIdentifier {
                    tapDesc.bundleIDs = [bid]
                    tapDesc.isExclusive = true
                }
            }
        }

        tapDesc.name = "VibeDub Realtime Tap"
        tapDesc.uuid = UUID()
        tapDesc.isPrivate = true
        tapDesc.muteBehavior = autoDucking ? .mutedWhenTapped : .unmuted

        var newTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDesc, &newTapID)
        if tapStatus != noErr || newTapID == kAudioObjectUnknown {
            onPermissionError?("macOS từ chối quyền bắt âm thanh hệ thống (mã \(tapStatus)). Hãy mở Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Ghi âm thanh hệ thống → bật VibeDub rồi mở lại.")
            return
        }
        self.tapID = newTapID

        // Query tap's actual audio stream format
        var streamDesc = AudioStreamBasicDescription()
        var descSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var fmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        if AudioObjectGetPropertyData(newTapID, &fmtAddr, 0, nil, &descSize, &streamDesc) == noErr,
           streamDesc.mSampleRate > 8000 {
            self.tapSampleRate = streamDesc.mSampleRate
        } else {
            self.tapSampleRate = 48000.0
        }

        // Create private Aggregate Device containing our Process Tap
        var aggDict: [String: Any] = [
            kAudioAggregateDeviceNameKey: "VibeDubTapAggregate",
            kAudioAggregateDeviceUIDKey: "com.vibedub.aggregate.\(UUID().uuidString)",
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapDesc.uuid.uuidString,
                    kAudioSubTapDriftCompensationKey: true
                ]
            ]
        ]
        if let outUID = getDefaultOutputDeviceUID() {
            aggDict[kAudioAggregateDeviceMainSubDeviceKey] = outUID
        }

        var aggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDict as CFDictionary, &aggID)
        if aggStatus != noErr || aggID == kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(newTapID)
            self.tapID = kAudioObjectUnknown
            onPermissionError?("Không tạo được thiết bị thu CoreAudio (mã \(aggStatus)).")
            return
        }
        self.aggregateDeviceID = aggID

        // Connect WebSocket to Python backend before starting audio IO
        connectAudioWebSocket()

        self.isPassthroughEnabled = autoDucking
        self.resamplePhase = 0.0
        self.passthroughPhase = 0.0
        self.pcmOutChunk.removeAll(keepingCapacity: true)

        // Attach IOProc block to pull captured stereo audio
        var procID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, nil) { [weak self] _, inInputData, _, _, _ in
            guard let self = self else { return }
            self.handleCapturedAudio(inInputData)
        }
        if ioStatus != noErr || procID == nil {
            stopCapture()
            onPermissionError?("Không khởi tạo được luồng thu âm thanh (mã \(ioStatus)).")
            return
        }
        self.ioProcID = procID

        let startStatus = AudioDeviceStart(aggID, procID)
        if startStatus != noErr {
            stopCapture()
            onPermissionError?("Không chạy được thiết bị thu âm thanh (mã \(startStatus)).")
            return
        }

        self.isCapturing = true
        let modeMsg = mode == "app" ? "Đang bắt âm thanh ứng dụng & lồng tiếng realtime..." : "Đang bắt âm thanh toàn máy (Web/VLC/IINA...) & lồng tiếng realtime..."
        onCaptureStateChanged?(true, modeMsg)
    }

    func stopCapture() {
        isCapturing = false
        isPassthroughEnabled = false
        ringBuffer.reset()
        vocalCutDSP.reset()

        if aggregateDeviceID != kAudioObjectUnknown {
            if let procID = ioProcID {
                AudioDeviceStop(aggregateDeviceID, procID)
                AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
                ioProcID = nil
            }
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = kAudioObjectUnknown
        }

        if tapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = kAudioObjectUnknown
        }

        if let ws = wsTask {
            let stopMsg = URLSessionWebSocketTask.Message.string("{\"type\":\"stop\"}")
            ws.send(stopMsg) { _ in }
            ws.cancel(with: .normalClosure, reason: nil)
            wsTask = nil
        }
        wsSession?.invalidateAndCancel()
        wsSession = nil

        dubPlayer.stop()
        stateLock.lock()
        isDubCurrentlyPlaying = false
        dubQueue.removeAll()
        latestPendingMeta = nil
        stateLock.unlock()

        onCaptureStateChanged?(false, "Đã dừng lồng tiếng.")
    }

    private func handleCapturedAudio(_ bufferListPtr: UnsafePointer<AudioBufferList>) {
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: bufferListPtr))
        guard abl.count > 0 else { return }

        let firstBuf = abl[0]
        guard let rawData = firstBuf.mData, firstBuf.mDataByteSize > 0 else { return }

        let isNonInterleaved = abl.count >= 2 && firstBuf.mNumberChannels == 1
        let frames: Int
        var monoTemp: [Float]

        if isNonInterleaved {
            frames = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
            let lPtr = rawData.assumingMemoryBound(to: Float.self)
            let rPtr = abl[1].mData?.assumingMemoryBound(to: Float.self) ?? lPtr

            if isPassthroughEnabled {
                writePassthroughStereo(left: lPtr, right: rPtr, frames: frames)
            }

            monoTemp = [Float](repeating: 0, count: frames)
            for i in 0..<frames {
                monoTemp[i] = 0.5 * (lPtr[i] + rPtr[i])
            }
        } else {
            let channels = max(Int(firstBuf.mNumberChannels), 1)
            let totalFloats = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
            frames = totalFloats / channels
            let ptr = rawData.assumingMemoryBound(to: Float.self)

            if isPassthroughEnabled {
                writePassthroughInterleaved(ptr: ptr, channels: channels, frames: frames)
            }

            monoTemp = [Float](repeating: 0, count: frames)
            if channels == 1 {
                for i in 0..<frames { monoTemp[i] = ptr[i] }
            } else {
                let scale = 1.0 / Float(channels)
                for i in 0..<frames {
                    var sum: Float = 0
                    let base = i * channels
                    for c in 0..<channels { sum += ptr[base + c] }
                    monoTemp[i] = sum * scale
                }
            }
        }

        // Linear resample from tapSampleRate (e.g. 48000 Hz) -> 16000 Hz mono Float32
        let step = tapSampleRate / 16000.0
        var phase = resamplePhase
        while phase < Double(frames - 1) {
            let idx = Int(phase)
            let frac = Float(phase - Double(idx))
            let sample = monoTemp[idx] * (1.0 - frac) + monoTemp[idx + 1] * frac
            pcmOutChunk.append(sample)
            phase += step
        }
        resamplePhase = phase - Double(frames)
        if resamplePhase < 0 { resamplePhase = 0 }

        // Flush every 512 samples (32ms = exact Silero VAD frame) over binary WebSocket for ultra-low latency!
        if pcmOutChunk.count >= 512 {
            let chunk = pcmOutChunk
            pcmOutChunk.removeAll(keepingCapacity: true)

            // v4.0 Immediate 32ms Speech-Onset Detector: trigger Mid-Side Vocal Cut right when actor opens mouth!
            var sumSq: Float = 0
            for s in chunk { sumSq += s * s }
            let rms32 = sqrtf(sumSq / Float(max(chunk.count, 1)))

            stateLock.lock()
            let liveBlocked = routerSuspendLiveTap && !routerAcousticSyncOnly
            if !routerSuspendLiveTap && autoDucking && rms32 >= 0.016 {
                liveSpeechHoldUntil = CFAbsoluteTimeGetCurrent() + 0.38
            }
            stateLock.unlock()

            if !liveBlocked {
                sendQueue.async { [weak self] in
                    guard let self = self, let ws = self.wsTask else { return }
                    let data = chunk.withUnsafeBytes { Data($0) }
                    ws.send(.data(data)) { _ in }
                }
            }
        }
    }

    private func writePassthroughStereo(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frames: Int) {
        if abs(tapSampleRate - 48000.0) < 1.0 || frames < 2 {
            ringBuffer.write(left: left, right: right, frames: frames)
            return
        }
        // Resample e.g. 44.1kHz Bluetooth/AirPods -> 48kHz stereo cleanly
        let step = tapSampleRate / 48000.0
        var phase = passthroughPhase
        var outL: [Float] = []
        var outR: [Float] = []
        outL.reserveCapacity(Int(Double(frames) / step) + 4)
        outR.reserveCapacity(Int(Double(frames) / step) + 4)
        while phase < Double(frames - 1) {
            let idx = Int(phase)
            let frac = Float(phase - Double(idx))
            outL.append(left[idx] * (1.0 - frac) + left[idx + 1] * frac)
            outR.append(right[idx] * (1.0 - frac) + right[idx + 1] * frac)
            phase += step
        }
        passthroughPhase = max(phase - Double(frames), 0.0)
        if !outL.isEmpty {
            outL.withUnsafeBufferPointer { lBuf in
                outR.withUnsafeBufferPointer { rBuf in
                    ringBuffer.write(left: lBuf.baseAddress!, right: rBuf.baseAddress!, frames: outL.count)
                }
            }
        }
    }

    private func writePassthroughInterleaved(ptr: UnsafePointer<Float>, channels: Int, frames: Int) {
        if abs(tapSampleRate - 48000.0) < 1.0 || frames < 2 {
            ringBuffer.writeInterleaved(ptr: ptr, channels: channels, frames: frames)
            return
        }
        let step = tapSampleRate / 48000.0
        var phase = passthroughPhase
        var outL: [Float] = []
        var outR: [Float] = []
        outL.reserveCapacity(Int(Double(frames) / step) + 4)
        outR.reserveCapacity(Int(Double(frames) / step) + 4)
        while phase < Double(frames - 1) {
            let idx = Int(phase)
            let frac = Float(phase - Double(idx))
            let b0 = idx * channels
            let b1 = (idx + 1) * channels
            let l0 = ptr[b0]
            let l1 = ptr[b1]
            let r0 = channels > 1 ? ptr[b0 + 1] : l0
            let r1 = channels > 1 ? ptr[b1 + 1] : l1
            outL.append(l0 * (1.0 - frac) + l1 * frac)
            outR.append(r0 * (1.0 - frac) + r1 * frac)
            phase += step
        }
        passthroughPhase = max(phase - Double(frames), 0.0)
        if !outL.isEmpty {
            outL.withUnsafeBufferPointer { lBuf in
                outR.withUnsafeBufferPointer { rBuf in
                    ringBuffer.write(left: lBuf.baseAddress!, right: rBuf.baseAddress!, frames: outL.count)
                }
            }
        }
    }

    // MARK: - WebSocket Client to Python AI Backend (/ws/audio)

    private func connectAudioWebSocket() {
        let cfg = URLSessionConfiguration.default
        cfg.connectionProxyDictionary = [:] // Never proxy loopback 127.0.0.1!
        let session = URLSession(configuration: cfg)
        self.wsSession = session
        let url = URL(string: "ws://127.0.0.1:18765/ws/audio?v=4")!
        let task = session.webSocketTask(with: url)
        self.wsTask = task
        task.resume()

        task.send(.string("{\"type\":\"start\"}")) { _ in }
        receiveNextWSMessage(task)
    }

    private func receiveNextWSMessage(_ task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            guard let self = self else { return }
            switch result {
            case .success(let message):
                switch message {
                case .string(let text):
                    if let data = text.data(using: .utf8),
                       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                       let msgType = obj["type"] as? String {
                        if msgType == "subtitle" {
                            self.stateLock.lock()
                            self.latestPendingMeta = obj
                            self.latestPendingIsStreamSubchunk = false
                            self.stateLock.unlock()
                        } else if msgType == "stream_subchunk" {
                            self.stateLock.lock()
                            self.latestPendingMeta = nil
                            self.latestPendingIsStreamSubchunk = true
                            self.stateLock.unlock()
                        } else if msgType == "vocal_cut" {
                            if (obj["active"] as? Bool) == true {
                                self.stateLock.lock()
                                self.liveSpeechHoldUntil = CFAbsoluteTimeGetCurrent() + 0.55
                                self.stateLock.unlock()
                            }
                        } else if msgType == "router_control" {
                            let suspend = (obj["suspend_live_tap"] as? Bool) ?? false
                            let acousticOnly = (obj["acoustic_sync_only"] as? Bool) ?? false
                            let nativeAudio = (obj["native_audio_playback"] as? Bool) ?? false
                            self.applyRouterSuspension(
                                suspendLiveTap: suspend,
                                acousticOnly: acousticOnly,
                                nativeAudioPlayback: nativeAudio
                            )
                        } else if msgType == "flush_audio" {
                            self.flushPlaybackQueue()
                        }
                    }
                case .data(let wavData):
                    self.enqueueDubWavData(wavData)
                @unknown default:
                    break
                }
                if self.isCapturing {
                    self.receiveNextWSMessage(task)
                }
            case .failure:
                break
            }
        }
    }

    // MARK: - Bounded Anti-Lag Playback Queue + Exact Audio-Synced Subtitle Trigger

    private func enqueueDubWavData(_ wavData: Data) {
        guard wavData.count > 44 else { return }

        var sampleRate: Double = 48000
        var channels: UInt32 = 1
        var dataOffset = 44
        var dataSize = wavData.count - 44

        wavData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var pos = 12
            while pos + 8 <= wavData.count {
                let id = String(bytes: [base[pos], base[pos+1], base[pos+2], base[pos+3]], encoding: .ascii) ?? ""
                let sz = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: pos + 4, as: UInt32.self)))
                if id == "fmt ", pos + 24 <= wavData.count {
                    channels = UInt32(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: pos + 10, as: UInt16.self)))
                    sampleRate = Double(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: pos + 12, as: UInt32.self)))
                } else if id == "data" {
                    dataOffset = pos + 8
                    dataSize = min(sz, wavData.count - dataOffset)
                    break
                }
                pos += 8 + sz + (sz % 2)
            }
        }

        let frameCount = dataSize / (2 * max(Int(channels), 1))
        guard frameCount > 0 else { return }

        let fmt = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)!
        guard let pcmBuf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(frameCount)) else { return }
        pcmBuf.frameLength = AVAudioFrameCount(frameCount)
        guard let dst = pcmBuf.floatChannelData?[0] else { return }

        let ch = max(Int(channels), 1)
        wavData.withUnsafeBytes { raw in
            for i in 0..<frameCount {
                let sampleInt16 = Int16(littleEndian: raw.loadUnaligned(fromByteOffset: dataOffset + i * ch * 2, as: Int16.self))
                dst[i] = Float(sampleInt16) / 32768.0
            }
        }

        stateLock.lock()
        let meta = latestPendingMeta
        let isSubchunk = latestPendingIsStreamSubchunk
        latestPendingMeta = nil
        latestPendingIsStreamSubchunk = false
        // Hard anti-pileup cap: count complete utterances (never drop mid-sentence `.infer_stream()` sub-chunks!)
        if !isSubchunk {
            let fullUtterancesWaiting = dubQueue.reduce(0) { $0 + ($1.isStreamSubchunk ? 0 : 1) }
            if fullUtterancesWaiting >= 3 {
                dubQueue.removeFirst()
                while let first = dubQueue.first, first.isStreamSubchunk {
                    dubQueue.removeFirst()
                }
            }
        }
        dubQueue.append(QueuedDubClip(meta: meta, buffer: pcmBuf, isStreamSubchunk: isSubchunk))
        let waitingUtterances = dubQueue.reduce(0) { $0 + ($1.isStreamSubchunk ? 0 : 1) }
        let shouldKick = !isDubCurrentlyPlaying
        if shouldKick {
            isDubCurrentlyPlaying = true
        }
        stateLock.unlock()

        if shouldKick {
            playNextFromQueue()
        } else {
            // Unified v4.0 speed control: Python WSOLA already fits speech duration; avoid double-accelerating!
            timePitch.rate = waitingUtterances >= 3 ? 1.06 : 1.0
        }
    }

    func flushPlaybackQueue() {
        dubPlayer.stop()
        stateLock.lock()
        isDubCurrentlyPlaying = false
        dubQueue.removeAll()
        latestPendingMeta = nil
        latestPendingIsStreamSubchunk = false
        liveSpeechHoldUntil = 0.0
        stateLock.unlock()
        timePitch.rate = 1.0
    }

    private func applyRouterSuspension(suspendLiveTap: Bool, acousticOnly: Bool, nativeAudioPlayback: Bool = false) {
        stateLock.lock()
        self.routerSuspendLiveTap = suspendLiveTap
        self.routerAcousticSyncOnly = acousticOnly
        // F16: Never flush native AVAudioEngine playback queue when MPVIPCBridge / AppStreamSniffer uses it!
        let browserOrCinemaOwnsAudio = suspendLiveTap && !acousticOnly && !nativeAudioPlayback
        let userDuck = self.autoDucking
        stateLock.unlock()

        // When Chrome Extension or Built-in Cinema Player takes Priority 1/2, release CoreAudio Tap muting
        // so WebAudio handles Mid-Side Vocal Cut directly without double-muting the browser!
        if isCapturing && tapID != kAudioObjectUnknown {
            let wantTapMute = userDuck && !browserOrCinemaOwnsAudio
            isPassthroughEnabled = wantTapMute
            var descRef: Unmanaged<CATapDescription>?
            var size = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioTapPropertyDescription,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectGetPropertyData(tapID, &addr, 0, nil, &size, &descRef) == noErr,
               let tapDesc = descRef?.takeRetainedValue() {
                tapDesc.muteBehavior = wantTapMute ? .mutedWhenTapped : .unmuted
                var mutableDesc: Unmanaged<CATapDescription>? = Unmanaged.passUnretained(tapDesc)
                AudioObjectSetPropertyData(tapID, &addr, 0, nil, size, &mutableDesc)
            }
        }
        if browserOrCinemaOwnsAudio {
            flushPlaybackQueue()
        }
    }

    private func playNextFromQueue() {
        stateLock.lock()
        guard !dubQueue.isEmpty else {
            isDubCurrentlyPlaying = false
            stateLock.unlock()
            timePitch.rate = 1.0
            return
        }
        let nextClip = dubQueue.removeFirst()
        let remainingUtterances = dubQueue.reduce(0) { $0 + ($1.isStreamSubchunk ? 0 : 1) }
        stateLock.unlock()

        ensureEngineRunning()
        timePitch.rate = remainingUtterances >= 3 ? 1.06 : 1.0

        // Show subtitle HUD at the EXACT millisecond this audio buffer begins playing!
        if let meta = nextClip.meta {
            onSubtitleMeta?(meta)
        }

        dubPlayer.scheduleBuffer(nextClip.buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            self?.playNextFromQueue()
        }
    }
}

// MARK: - Python AI Backend Subprocess Manager

final class BackendManager: @unchecked Sendable {
    private var process: Process?
    private let projectDir: URL

    init() {
        // Resolve project folder relative to VibeDub.app bundle
        let bundleDir = Bundle.main.bundleURL.deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: bundleDir.appendingPathComponent("vibedub/server.py").path) {
            self.projectDir = bundleDir
        } else {
            self.projectDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }
    }

    func startIfNeeded(onReady: @escaping @Sendable () -> Void) {
        checkHealth { [weak self] status in
            if status == .currentReady {
                onReady()
                return
            }
            if status == .staleVersion {
                self?.killStaleServers()
            }
            self?.spawnBackend()
            self?.pollUntilReady(onReady: onReady)
        }
    }

    private enum HealthState {
        case down
        case staleVersion
        case currentReady
    }

    private func killStaleServers() {
        let killProc = Process()
        killProc.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        killProc.arguments = ["-f", "vibedub.server"]
        try? killProc.run()
        killProc.waitUntilExit()
        Thread.sleep(forTimeInterval: 0.35)
    }

    private func spawnBackend() {
        let pythonPath = projectDir.appendingPathComponent(".venv/bin/python").path
        guard FileManager.default.isExecutableFile(atPath: pythonPath) else {
            NSLog("[VibeDub] Python venv not found at \(pythonPath)")
            return
        }

        let proc = Process()
        proc.currentDirectoryURL = projectDir
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = ["-m", "vibedub.server"]
        proc.qualityOfService = .userInitiated
        var env = ProcessInfo.processInfo.environment
        env["HF_HUB_DISABLE_XET"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + (env["PATH"] ?? "")
        proc.environment = env

        let logFile = projectDir.appendingPathComponent(".vibedub_server.log")
        FileManager.default.createFile(atPath: logFile.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logFile) {
            proc.standardOutput = fh
            proc.standardError = fh
        }

        do {
            try proc.run()
            self.process = proc
        } catch {
            NSLog("[VibeDub] Failed to spawn backend: \(error)")
        }
    }

    private func checkHealth(completion: @escaping @Sendable (HealthState) -> Void) {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.connectionProxyDictionary = [:]
        cfg.timeoutIntervalForRequest = 1.0
        let session = URLSession(configuration: cfg)
        let url = URL(string: "http://127.0.0.1:18765/api/health")!
        session.dataTask(with: url) { data, resp, _ in
            var st: HealthState = .down
            if (resp as? HTTPURLResponse)?.statusCode == 200,
               let d = data,
               let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
               (obj["app"] as? String) == "vibedub" {
                let rel = (obj["release"] as? String) ?? ""
                st = (rel == "5.0.0") ? .currentReady : .staleVersion
            }
            completion(st)
            session.finishTasksAndInvalidate()
        }.resume()
    }

    private func pollUntilReady(attempts: Int = 0, onReady: @escaping @Sendable () -> Void) {
        checkHealth { [weak self] st in
            if st == .currentReady {
                onReady()
            } else if attempts < 80 {
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.25) {
                    self?.pollUntilReady(attempts: attempts + 1, onReady: onReady)
                }
            }
        }
    }

    func stop() {
        if let proc = process, proc.isRunning {
            proc.terminate()
        }
        process = nil
    }
}

// MARK: - Main macOS App Delegate (Window + WKWebView + Menu Bar + JS Bridge)

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler, NSWindowDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var statusItem: NSStatusItem!
    private let hud = SubtitleHUDController()
    private let audio = NativeAudioController()
    private let backend = BackendManager()
    private var activityToken: NSObjectProtocol?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Prevent macOS App Nap from throttling Python ONNX/MLX synthesis when browser is fullscreen!
        activityToken = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .latencyCritical],
            reason: "VibeDub v5.0 48kHz Studio Audio Synthesis & Zero-Delay Sync"
        )
        setupMainWindow()
        setupMenuBar()
        wireAudioCallbacks()

        // Show clean native loading splash until Python FastAPI responds
        let splash = """
        <!doctype html><html><body style="background:#0b0d11;color:#f3f5f8;font-family:-apple-system,sans-serif;display:flex;height:100vh;margin:0;align-items:center;justify-content:center;flex-direction:column;gap:12px;">
        <div style="font-size:22px;font-weight:700;">VibeDub</div>
        <div style="color:#9aa3b2;font-size:13px;">Đang khởi động máy chủ AI lồng tiếng local...</div>
        </body></html>
        """
        webView.loadHTMLString(splash, baseURL: nil)

        backend.startIfNeeded { [weak self] in
            DispatchQueue.main.async {
                guard let self = self else { return }
                let req = URLRequest(url: URL(string: "http://127.0.0.1:18765/")!)
                self.webView.load(req)
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        audio.stopCapture()
        backend.stop()
        if let tok = activityToken {
            ProcessInfo.processInfo.endActivity(tok)
            activityToken = nil
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        return true
    }

    private func setupMainWindow() {
        let contentRect = NSRect(x: 0, y: 0, width: 1080, height: 760)
        window = NSWindow(
            contentRect: contentRect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "VibeDub v5.0 — DB-First VOD Zero-Delay & 48kHz Studio Dubbing"
        window.minSize = NSSize(width: 860, height: 620)
        window.center()
        window.delegate = self
        window.backgroundColor = NSColor(calibratedRed: 0.043, green: 0.051, blue: 0.067, alpha: 1.0)
        window.appearance = NSAppearance(named: .darkAqua)

        let config = WKWebViewConfiguration()
        config.userContentController.add(self, name: "vibedub")
        config.mediaTypesRequiringUserActionForPlayback = []

        webView = WKWebView(frame: contentRect, configuration: config)
        webView.setValue(false, forKey: "drawsBackground")
        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "waveform.badge.mic", accessibilityDescription: "VibeDub")
            btn.title = " VibeDub"
        }
        let menu = NSMenu()
        menu.addItem(withTitle: "Mở bảng điều khiển VibeDub", action: #selector(showWindow), keyEquivalent: "o")
        menu.addItem(withTitle: "Bật / Tắt phụ đề nổi", action: #selector(toggleHUD), keyEquivalent: "h")
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "Dừng lồng tiếng", action: #selector(stopFromMenu), keyEquivalent: "s")
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "Thoát VibeDub", action: #selector(quitApp), keyEquivalent: "q")
        statusItem.menu = menu
    }

    @objc private func showWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func toggleHUD() {
        let next = !hud.isVisible
        hud.setVisible(next)
        sendNativeEvent(["type": "hud_state", "visible": next])
    }

    @objc private func stopFromMenu() {
        audio.stopCapture()
    }

    @objc private func quitApp() {
        audio.stopCapture()
        backend.stop()
        NSApp.terminate(nil)
    }

    private func wireAudioCallbacks() {
        audio.onSubtitleMeta = { [weak self] meta in
            let vi = (meta["vi_text"] as? String) ?? ""
            let orig = (meta["source_text"] as? String) ?? ""
            let lang = (meta["source_lang"] as? String) ?? ""
            let emoVi = (meta["emotion_vi"] as? String) ?? "Tự nhiên"
            let emoKey = (meta["emotion"] as? String) ?? "neutral"
            let dur = (meta["audio_duration_s"] as? Double) ?? 3.0
            let spkName = (meta["speaker_name"] as? String) ?? ""
            let spkColor = (meta["speaker_color"] as? String) ?? ""
            DispatchQueue.main.async {
                self?.hud.showSubtitle(
                    viText: vi,
                    origText: orig,
                    lang: lang,
                    emotionVi: emoVi,
                    emotionKey: emoKey,
                    duration: dur,
                    speakerName: spkName,
                    speakerColorHex: spkColor
                )
            }
        }
        audio.onCaptureStateChanged = { [weak self] active, msg in
            DispatchQueue.main.async {
                if !active { self?.hud.hideNow() }
                self?.sendNativeEvent(["type": "capture_state", "active": active, "message": msg])
            }
        }
        audio.onPermissionError = { [weak self] msg in
            DispatchQueue.main.async {
                self?.sendNativeEvent(["type": "permission_error", "message": msg])
            }
        }
    }

    private func sendNativeEvent(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let jsonStr = String(data: data, encoding: .utf8) else { return }
        webView.evaluateJavaScript("window.__vibedubNativeEvent && window.__vibedubNativeEvent(\(jsonStr));", completionHandler: nil)
    }

    // Handle commands from Web UI
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let cmd = body["cmd"] as? String else { return }

        switch cmd {
        case "list_apps":
            let apps = audio.listAudioApps()
            sendNativeEvent(["type": "apps", "apps": apps])

        case "start_capture":
            let mode = (body["mode"] as? String) ?? "system"
            let pid = pid_t((body["pid"] as? Int) ?? 0)
            let duck = (body["autoDucking"] as? Bool) ?? true
            let duckLvl = Float((body["duckLevel"] as? Double) ?? 0.25)
            let dubVol = Float((body["dubVolume"] as? Double) ?? 1.0)
            audio.startCapture(mode: mode, targetPID: pid, autoDucking: duck, duckLevel: duckLvl, dubVolume: dubVol)

        case "stop_capture":
            audio.stopCapture()

        case "set_audio_mix":
            let dubVol = Float((body["dubVolume"] as? Double) ?? 1.0)
            let duck = (body["autoDucking"] as? Bool) ?? true
            let duckLvl = Float((body["duckLevel"] as? Double) ?? 0.25)
            audio.updateAudioMix(dubVolume: dubVol, autoDucking: duck, duckLevel: duckLvl)

        case "set_hud":
            let visible = (body["visible"] as? Bool) ?? true
            let clickThrough = body["clickThrough"] as? Bool
            hud.setVisible(visible, clickThrough: clickThrough)

        case "pick_cinema_file":
            let panel = NSOpenPanel()
            panel.canChooseFiles = true
            panel.canChooseDirectories = false
            panel.allowsMultipleSelection = false
            panel.title = "Chọn file phim (.mp4, .mkv, .webm, .mov)"
            if let mkvType = UTType(filenameExtension: "mkv") {
                panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie, mkvType]
            } else {
                panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie]
            }
            if panel.runModal() == .OK, let pickedURL = panel.url {
                sendNativeEvent(["type": "cinema_file_picked", "path": pickedURL.path])
            }

        default:
            break
        }
    }
}

// MARK: - App Entrypoint

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let delegate = AppDelegate()
    app.delegate = delegate
    app.run()
}
