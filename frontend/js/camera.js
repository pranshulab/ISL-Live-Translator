import {
    processRecognitionFrame,
    resetRecognition
} from "./recognition.js";
import {
    FilesetResolver,
    HolisticLandmarker
} from "@mediapipe/tasks-vision";

// Camera elements
const video = document.getElementById("webcam");
const canvas = document.getElementById("outputCanvas");
const ctx = canvas.getContext("2d");

const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const statusText =
    document.getElementById("status") ||
    document.getElementById("stageHint");

if (!statusText) {
    console.error(
        "Camera status element not found. Check #status and #stageHint in index.html"
    );
}

// Landmark information
const poseCount = document.getElementById("poseCount");
const faceCount = document.getElementById("faceCount");
const leftHandCount = document.getElementById("leftHandCount");
const rightHandCount = document.getElementById("rightHandCount");
const fpsElement = document.getElementById("fps");
const landmarkData = document.getElementById("landmarkData");

// Recorder elements
const signLabel = document.getElementById("signLabel");
const recordButton = document.getElementById("recordButton");
const finishButton = document.getElementById("finishButton");
const recordingStatus = document.getElementById("recordingStatus");
const recordingTime = document.getElementById("recordingTime");
const frameCount = document.getElementById("frameCount");
const recordingMessage = document.getElementById("recordingMessage");

// Configuration
const RECORD_DURATION_MS = 3000;
const TARGET_FRAME_INTERVAL_MS = 1000 / 30;

// Application state
let holistic = null;
let cameraStream = null;
let animationId = null;
let lastVideoTime = -1;
let previousFrameTime = 0;

let recording = false;
let recordingStartedAt = 0;
let lastRecordedFrameAt = 0;
let recordedFrames = [];
let recordingTimer = null;

// Handle flat or nested landmark arrays.
function getLandmarkSet(value) {
    if (!Array.isArray(value) || value.length === 0) {
        return [];
    }

    return Array.isArray(value[0]) ? value[0] : value;
}

// Convert landmarks into plain JSON-friendly objects.
function serializeLandmarks(landmarks) {
    return landmarks.map(point => {
        const result = {
            x: point.x,
            y: point.y,
            z: point.z
        };

        if (typeof point.visibility === "number") {
            result.visibility = point.visibility;
        }

        if (typeof point.presence === "number") {
            result.presence = point.presence;
        }

        return result;
    });
}

// Draw landmark points.
function drawLandmarks(landmarks, color, radius = 3) {
    for (const point of landmarks) {
        if (
            typeof point.x !== "number" ||
            typeof point.y !== "number"
        ) {
            continue;
        }

        ctx.beginPath();
        ctx.arc(
            point.x * canvas.width,
            point.y * canvas.height,
            radius,
            0,
            Math.PI * 2
        );

        ctx.fillStyle = color;
        ctx.fill();
    }
}

// Initialize MediaPipe.
async function initializeModel() {
    statusText.textContent = "Loading MediaPipe model...";

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm"
    );

    holistic = await HolisticLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath: "/models/holistic_landmarker.task"
            },
            runningMode: "VIDEO"
        }
    );

    statusText.textContent = "MediaPipe model loaded";
}

// Start webcam.
async function startCamera() {
    try {
        startButton.disabled = true;
        statusText.textContent = "Requesting webcam access...";

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 960 },
                height: { ideal: 720 },
                facingMode: "user"
            },
            audio: false
        });

        video.srcObject = cameraStream;
        await video.play();

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        if (!holistic) {
            await initializeModel();
        }

        stopButton.disabled = false;
        recordButton.disabled = false;

        statusText.textContent =
            "Camera running - detecting landmarks";

        lastVideoTime = -1;
        previousFrameTime = performance.now();

        renderLoop();

    } catch (error) {
        console.error("Initialization error:", error);
        statusText.textContent = `Error: ${error.message}`;
        stopCamera();
    } finally {
        startButton.disabled = false;
    }
}

// Store one frame of landmark data.
function captureFrame(results, timestamp) {
    const pose = getLandmarkSet(results.poseLandmarks);
    const face = getLandmarkSet(results.faceLandmarks);
    const leftHand = getLandmarkSet(results.leftHandLandmarks);
    const rightHand = getLandmarkSet(results.rightHandLandmarks);

    return {
        timestamp_ms: Math.round(timestamp - recordingStartedAt),

        pose: serializeLandmarks(pose),
        face: serializeLandmarks(face),
        left_hand: serializeLandmarks(leftHand),
        right_hand: serializeLandmarks(rightHand)
    };
}

// Start recording a sign.
function startRecording() {
    if (!cameraStream || !holistic || recording) {
        return;
    }

    recording = true;
    recordedFrames = [];

    recordingStartedAt = performance.now();
    lastRecordedFrameAt = 0;

    recordButton.disabled = true;
    finishButton.disabled = false;
    signLabel.disabled = true;

    recordingStatus.textContent = "Recording";
    recordingMessage.textContent =
        `Perform the sign: ${signLabel.value}`;

    recordingTimer = setInterval(() => {
        const elapsed = performance.now() - recordingStartedAt;

        recordingTime.textContent =
            `${(elapsed / 1000).toFixed(1)} s`;

        frameCount.textContent = recordedFrames.length;

        if (elapsed >= RECORD_DURATION_MS) {
            finishRecording();
        }
    }, 100);
}

// Stop and save the recording.
function finishRecording() {
    if (!recording) {
        return;
    }

    recording = false;

    clearInterval(recordingTimer);
    recordingTimer = null;

    finishButton.disabled = true;
    recordButton.disabled = !cameraStream;
    signLabel.disabled = false;

    recordingStatus.textContent = "Saving...";
    recordingMessage.textContent = "Preparing dataset sample...";

    if (recordedFrames.length === 0) {
        recordingStatus.textContent = "No frames captured";
        recordingMessage.textContent =
            "No frames were captured. Please try again.";
        return;
    }

    const label = signLabel.value;

    const sample = {
        dataset_name: "ISL_Custom_Landmark_Dataset",
        schema_version: "1.0",
        label: label,
        recorded_at: new Date().toISOString(),

        recording: {
            duration_ms: Math.round(
                performance.now() - recordingStartedAt
            ),
            frame_count: recordedFrames.length,
            target_fps: 30,
            coordinate_format: "MediaPipe normalized landmarks"
        },

        landmark_schema: {
            pose: 33,
            face: 478,
            left_hand: 21,
            right_hand: 21,
            missing_landmarks: "Empty arrays"
        },

        frames: recordedFrames
    };

    downloadSample(sample, label);

    recordingStatus.textContent = "Saved";
    recordingTime.textContent =
        `${(sample.recording.duration_ms / 1000).toFixed(1)} s`;
    frameCount.textContent = recordedFrames.length;

    recordingMessage.textContent =
        `Successfully saved ${label} with ${recordedFrames.length} frames.`;

    console.log("Recorded ISL sample:", sample);
}

// Download JSON file.
function downloadSample(sample, label) {
    const json = JSON.stringify(sample, null, 2);

    const blob = new Blob([json], {
        type: "application/json"
    });

    const url = URL.createObjectURL(blob);

    const timestamp = new Date()
        .toISOString()
        .replace(/[:.]/g, "-");

    const filename = `isl_${label}_${timestamp}.json`;

    const link = document.createElement("a");
    link.href = url;
    link.download = filename;

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
}

// Process each new video frame.
function renderLoop() {
    if (!holistic || video.readyState < 2) {
        animationId = requestAnimationFrame(renderLoop);
        return;
    }

    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;

        const timestamp = performance.now();

        const results = holistic.detectForVideo(
            video,
            timestamp
        );
        processRecognitionFrame(results);

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const pose = getLandmarkSet(results.poseLandmarks);
        const face = getLandmarkSet(results.faceLandmarks);
        const leftHand = getLandmarkSet(results.leftHandLandmarks);
        const rightHand = getLandmarkSet(results.rightHandLandmarks);

        drawLandmarks(pose, "#22c55e", 4);
        drawLandmarks(face, "#facc15", 1);
        drawLandmarks(leftHand, "#38bdf8", 4);
        drawLandmarks(rightHand, "#f472b6", 4);

        poseCount.textContent = pose.length;
        faceCount.textContent = face.length;
        leftHandCount.textContent = leftHand.length;
        rightHandCount.textContent = rightHand.length;

        const frameTime = performance.now();
        const elapsed = frameTime - previousFrameTime;

        if (elapsed > 0) {
            fpsElement.textContent =
                (1000 / elapsed).toFixed(1);
        }

        previousFrameTime = frameTime;

        landmarkData.textContent = JSON.stringify({
            pose: pose.slice(0, 3),
            leftHand: leftHand.slice(0, 3),
            rightHand: rightHand.slice(0, 3)
        }, null, 2);

        // Capture frames during an active recording.
        if (
            recording &&
            timestamp - lastRecordedFrameAt >= TARGET_FRAME_INTERVAL_MS
        ) {
            recordedFrames.push(captureFrame(results, timestamp));
            lastRecordedFrameAt = timestamp;

            frameCount.textContent = recordedFrames.length;
        }
    }

    animationId = requestAnimationFrame(renderLoop);
}

// Stop webcam.
function stopCamera() {
    if (recording) {
        finishRecording();
    }

    if (animationId !== null) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    video.srcObject = null;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    stopButton.disabled = true;
    recordButton.disabled = true;
    finishButton.disabled = true;

    statusText.textContent = "Camera stopped";

    poseCount.textContent = "0";
    faceCount.textContent = "0";
    leftHandCount.textContent = "0";
    rightHandCount.textContent = "0";
    fpsElement.textContent = "0";

    landmarkData.textContent = "Waiting for camera...";
    recordingStatus.textContent = "Not recording";


    resetRecognition();
}

// Button events.
startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
recordButton.addEventListener("click", startRecording);
finishButton.addEventListener("click", finishRecording);
