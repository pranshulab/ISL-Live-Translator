
const API_URL = "http://127.0.0.1:8000/predict";

const FRAME_COUNT = 32;
const FEATURE_COUNT = 225;
const PREDICTION_INTERVAL = 700;

const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("predictionConfidence");
const predictionStatus = document.getElementById("predictionStatus");
const recognitionMessage = document.getElementById("recognitionMessage");
const speakButton = document.getElementById("speakButton");

let frameBuffer = [];
let predictionInProgress = false;
let lastPredictionTime = 0;
let latestRecognizedWord = "";


function getPoints(landmarks, expectedCount) {
    let points = Array.isArray(landmarks) ? landmarks : [];

    // Handle MediaPipe nested landmark arrays
    if (points.length > 0 && Array.isArray(points[0])) {
        points = points[0];
    }

    const output = [];

    for (let i = 0; i < expectedCount; i++) {
        const point = points[i];

        if (point) {
            output.push(
                Number.isFinite(point.x) ? point.x : 0,
                Number.isFinite(point.y) ? point.y : 0,
                Number.isFinite(point.z) ? point.z : 0
            );
        } else {
            output.push(0, 0, 0);
        }
    }

    return output;
}


function makeFeatureVector(results) {
    const pose = getPoints(results.poseLandmarks, 33);
    const leftHand = getPoints(results.leftHandLandmarks, 21);
    const rightHand = getPoints(results.rightHandLandmarks, 21);

    return [...pose, ...leftHand, ...rightHand];
}

export async function processRecognitionFrame(results) {
    const leftHand = results.leftHandLandmarks || [];
    const rightHand = results.rightHandLandmarks || [];

    // Avoid predicting when neither hand is detected.
    if (leftHand.length === 0 && rightHand.length === 0) {
        return;
    }

    const now = performance.now();

    // Keep approximately 30 frames per second.
    if (now - lastPredictionTime < 33) return;
    lastPredictionTime = now;

    const frame = makeFeatureVector(results);

    if (frame.length !== FEATURE_COUNT) return;

    frameBuffer.push(frame);

    if (frameBuffer.length > FRAME_COUNT) {
        frameBuffer.shift();
    }

    if (
        frameBuffer.length === FRAME_COUNT &&
        !predictionInProgress &&
        now - (window.lastISLPrediction || 0) >= PREDICTION_INTERVAL
    ) {
        window.lastISLPrediction = now;
        await sendPrediction([...frameBuffer]);
    }
}


async function sendPrediction(frames) {
    predictionInProgress = true;
    predictionStatus.textContent = "Recognizing sign...";

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            credentials: "include", // Send login session cookie
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ frames })
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(
                errorData.detail || `Backend returned HTTP ${response.status}`
            );
        }

        const result = await response.json();

        latestRecognizedWord = result.prediction;

        predictionText.textContent = result.prediction;
        confidenceText.textContent =
            `${(result.confidence * 100).toFixed(1)}%`;

        predictionStatus.textContent = "Recognition complete";
        recognitionMessage.textContent =
            "Show another sign to update the prediction.";

        speakButton.disabled = false;

    } catch (error) {
        console.error("Recognition error:", error);

        predictionStatus.textContent = "Recognition failed";
        recognitionMessage.textContent = error.message;
    } finally {
        predictionInProgress = false;
    }
}

speakButton.addEventListener("click", () => {
    if (!latestRecognizedWord) return;

    window.speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(latestRecognizedWord);
    speech.lang = "en-IN";
    speech.rate = 0.9;

    window.speechSynthesis.speak(speech);
});

export function resetRecognition() {
    frameBuffer = [];
    latestRecognizedWord = "";
    predictionText.textContent = "--";
    confidenceText.textContent = "--";
    predictionStatus.textContent = "Waiting for signs...";
    speakButton.disabled = true;
}
