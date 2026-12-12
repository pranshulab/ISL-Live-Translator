# IS-Setu — Project Documentation

**Project:** IS-Setu — Indian Sign Language (ISL) Live Translator  
**Project type:** AI/ML research and web application  
**Documentation status:** Describes the implementation and experiments completed so far  
**Local development environment:** Windows, Python 3.11, CPU inference

---

## 1. Project overview

IS-Setu is a web-based project intended to make communication more accessible
between people who use Indian Sign Language (ISL) and people who communicate
primarily through text or speech.

The current working milestone focuses on **camera-based recognition of
individual/isolated signs**. The browser captures a sequence of body and hand
landmarks, sends the numerical landmark sequence to a Python API, and receives
a predicted English label and confidence score.

The broader project direction includes:

- Sign-to-text: camera input → recognized sign label in text.
- Text-to-sign: text input → corresponding sign representation. The current
  interface has a vocabulary/lookup experience; a complete sign-avatar or
  sign-video generation system is not yet integrated.
- Speech output: read recognized text aloud using browser speech capability
  where enabled by the frontend.
- User accounts: email/password registration and login, Google OAuth login,
  and a profile page.
- A more complete accessible communication platform in later milestones.

**Current scope:** The trained model supports 28 isolated classes. It does not
yet translate continuous signing into complete grammatical sentences.

## 2. Current application workflow

### 2.1 Sign-to-text pipeline

1. The user signs in to IS-Setu.
2. The user opens the Sign-to-Text screen and grants webcam permission.
3. The frontend uses MediaPipe Tasks Vision / Holistic Landmarker to detect
   pose, face, and hand landmarks.
4. The recognition code collects landmark frames into a fixed-length sequence.
5. A sequence of 32 frames is prepared. The model input from the frontend
   contains 225 values per frame.
6. The frontend sends the sequence as JSON to the FastAPI `/predict` endpoint.
7. The backend validates the shape and values, normalizes the landmarks, and
   adds two hand-visibility flags.
8. The resulting tensor has shape `(1, 32, 227)` and is passed to the trained
   Attention-GRU model.
9. The backend calculates class probabilities and returns the top prediction
   and top-five alternatives.
10. The frontend displays the predicted label and confidence. The user can
    activate speech output if that control is available.

### 2.2 Authentication workflow

- Email/password registration uses the backend signup endpoint.
- Email/password login uses the backend login endpoint.
- Passwords are stored as password hashes, not as plain-text passwords.
- Google sign-in redirects the user through the configured Google OAuth flow.
- The OAuth callback establishes the user's session.
- Session cookies are used by the frontend when calling authenticated APIs.
- `/api/me` reports whether the current browser session is authenticated.
- The `/predict` endpoint checks for a logged-in session and rejects requests
  without one.
- The profile page reads the signed-in user's account information.
- Logout clears the session.

The login page's Google button is a custom-styled link to the real OAuth
endpoint. The actual authentication is performed through Google's OAuth
service; the local button itself does not authenticate the user.

## 3. Technology stack used so far

| Area | Technology | Purpose |
|---|---|---|
| Frontend structure | HTML5 | Login, profile, home, and application pages |
| Frontend styling | CSS3 | Responsive layout and IS-Setu teal/gold design |
| Frontend behaviour | JavaScript (ES modules) | Navigation, authentication requests, camera and recognition flow |
| Frontend development server | Vite | Local frontend development server |
| Camera / landmarks | MediaPipe Tasks Vision | Browser-based landmark detection |
| Backend API | Python + FastAPI | REST API and application endpoints |
| API validation | Pydantic | Validation of incoming prediction request data |
| Numerical processing | NumPy | Landmark arrays, visibility flags, normalization |
| Machine learning | PyTorch | Loading and running the trained neural network |
| Sequence model | Attention-GRU | Temporal modelling and isolated-sign classification |
| Configuration | python-dotenv | Loading project configuration from `.env` |
| Authentication sessions | Starlette SessionMiddleware | Browser session cookie support |
| Google sign-in | Authlib / Google OAuth | Google account authentication flow |
| Database | MongoDB / PyMongo (as configured in the backend) | User account persistence |
| Password security | PBKDF2 password hashing through the configured password-hashing library | Secure password verification |
| Development server | Uvicorn | Runs the FastAPI application |
| Model development | Google Colab (training workflow) | Training/experimentation environment |

The exact installed package versions should be recorded from the project's
active Python environment and `package-lock.json` before a formal release.

## 4. Dataset and data sources

### 4.1 Dataset used for the current 28-class recognition model

The current isolated-sign model was developed using the Hugging Face dataset:

**Dataset repository:** `vidit031/isl-isolated-40words`  
**Platform:** Hugging Face Datasets  
**Use in this project:** Source dataset for the isolated-sign recognition
experiment.

The working subset/processed dataset used in the current model contains:

- 585 samples
- 28 selected sign classes
- 32 frames per model sequence
- Landmark-based numerical input rather than raw RGB frames at inference time

The model's class mapping is:

| Class ID | Label |
|---:|---|
| 0 | drink |
| 1 | eat |
| 2 | father |
| 3 | food |
| 4 | friend |
| 5 | go |
| 6 | he |
| 7 | hello |
| 8 | help |
| 9 | hospital |
| 10 | market |
| 11 | mother |
| 12 | no |
| 13 | please |
| 14 | school |
| 15 | she |
| 16 | sister |
| 17 | sit |
| 18 | student |
| 19 | tea |
| 20 | teacher |
| 21 | thank you |
| 22 | today |
| 23 | water |
| 24 | what |
| 25 | where |
| 26 | yes |
| 27 | you |

**Dataset caution:** The source repository name refers to 40 words, but the
current trained model's label file contains 28 classes. The model must be
evaluated against its actual 28-class label mapping, not described as a
40-class model.

### 4.2 Landmark features

The current model does not directly classify the webcam's raw image pixels.
The browser first extracts landmark coordinates.

Per frame, the raw feature vector is made from:

- Pose landmarks: 33 landmarks × 3 coordinates = 99 values.
- Left-hand landmarks: 21 landmarks × 3 coordinates = 63 values.
- Right-hand landmarks: 21 landmarks × 3 coordinates = 63 values.

Total: 99 + 63 + 63 = **225 raw values per frame**.

For 32 frames, the raw sequence shape is:

`(32, 225)`

The backend adds two hand-visibility flags, one for each hand, resulting in:

`(32, 227)`

The batch dimension is added before inference:

`(1, 32, 227)`

The face landmarks are detected/drawn by the browser where configured, but the
current model input described above consists of pose and both hands. Face
landmarks are not part of the 225-feature model input.

### 4.3 Other dataset research: iSign

An additional dataset explored during project research was:

**Hugging Face repository:** `Exploration-Lab/iSign`  
**Metadata file examined:** `iSign_v1.1.csv`  
**Recorded CSV shape:** 127,237 rows and 2 columns (`uid`, `text`)  
**Missing values recorded:** 391 in `text`; 0 in `uid`  
**Unique UIDs:** 127,237  
**Unique video IDs recorded in the inspection:** 6,058

The iSign metadata was examined as part of investigating a larger ISL
translation direction. Its pose archives were very large, and the current
28-class live recognition model was developed separately using the
`vidit031/isl-isolated-40words` dataset.

**Do not state that the current Attention-GRU model was trained on iSign.**
The iSign exploration and the current isolated-word model are separate
project activities.

### 4.4 Dataset licensing and responsible use

Before redistributing data, model weights, derived files, or a public demo,
check the current licence and usage conditions of the exact dataset version.
The earlier iSign repository information indicated a
CC BY-NC-SA 4.0 non-commercial share-alike licence; verify the repository's
current licence and access conditions before use.

Do not assume that the isolated-word dataset has the same licence. Check its
Hugging Face dataset card and any original dataset terms. Give appropriate
attribution and do not use data outside the permissions granted by its
licence.

## 5. Machine-learning model

### 5.1 Model type

The current recognition model is an **Attention-GRU** sequence classifier
implemented in PyTorch.

A GRU (Gated Recurrent Unit) processes a sequence over time. This is useful
because a sign is represented by movement and changing landmark positions,
not merely by one still frame.

The model architecture used by the backend is:

- Input feature size: 227
- GRU hidden size: 64
- GRU layers: 2
- Bidirectional GRU: enabled
- Batch-first sequence format: enabled
- GRU dropout: 0.2
- Temporal attention:
  - Linear layer from 128 to 64
  - Tanh activation
  - Linear layer from 64 to 1
  - Softmax across the time dimension
- Classifier:
  - LayerNorm over 128 features
  - Dropout
  - Linear 128 → 64
  - ReLU
  - Dropout
  - Linear 64 → 28 classes

The two directions of the bidirectional GRU produce 128 features per time
step. Attention assigns weights to time steps, and a weighted context vector
is passed to the classifier.

### 5.2 Preprocessing

The backend performs the following operations:

1. Convert submitted frames to a NumPy float32 array.
2. Require the exact shape `(32, 225)`.
3. Reject NaN and infinite values.
4. Split the features into pose, left-hand, and right-hand sections.
5. Determine whether each hand is visible in each frame.
6. Normalize pose, left hand, and right hand with the stored training
   statistics in `preprocessing.npz`.
7. Keep an invisible hand's normalized features at zero.
8. Append left-hand and right-hand visibility flags.
9. Convert the resulting array to a PyTorch tensor.
10. Add a batch dimension and run inference.

The preprocessing file must match the model checkpoint. Do not replace or
recalculate normalization statistics independently without retraining or
validating the model pipeline.

### 5.3 Model files

The backend currently expects these files:

`backend/models/best_attention_gru.pth`  
`backend/models/preprocessing.npz`  
`backend/models/class_labels.json`

The checkpoint contains the model state and architecture values used when
constructing the model. The label file maps output indices to sign labels.
The preprocessing archive stores normalization statistics.

### 5.4 Reported evaluation results

The recorded independent evaluation figures for the current experiment are:

- Test accuracy: **75.21%**
- Macro F1-score: **71.24%**

These figures describe the evaluated experiment and should be reported with
the dataset split and evaluation procedure in a formal thesis/report.

The dataset is small, and the model has shown an overfitting/generalization
gap. Accuracy can vary for people, signing styles, camera positions, lighting,
and backgrounds not represented in the training data. Do not claim that the
system recognizes every ISL sign or translates arbitrary sentences.

## 6. Backend API

The FastAPI application currently includes these important routes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Basic API status information |
| GET | `/health` | Model/API health information |
| POST | `/predict` | Predicts a sign from 32 frames of landmarks; requires an authenticated session |
| POST | `/api/signup` | Registers an account |
| POST | `/api/login` | Logs in with email and password |
| GET | `/api/me` | Returns current authentication status and user information |
| GET | `/auth/login` | Starts Google OAuth |
| GET | `/auth/callback` | Handles Google's OAuth callback |
| GET | `/auth/logout` | Clears the session and redirects to the frontend |

Interactive API documentation is available locally at:

`http://127.0.0.1:8000/docs`

### Prediction request format

The `/predict` endpoint expects JSON containing a `frames` array. The array
must contain 32 frames, with 225 numeric values in every frame.

Conceptual structure:

```json
{
  "frames": [
    [0.0, 0.0, 0.0],
    ["... remaining values for each frame ..."]
  ]
}
```

The example above is abbreviated for explanation; an actual request must
contain exactly 32 rows of 225 numeric values.

Successful response structure:

```json
{
  "prediction": "hello",
  "confidence": 0.82,
  "top_5": [
    {
      "label": "hello",
      "class_id": 7,
      "confidence": 0.82
    }
  ]
}
```

The numbers above are illustrative only, not a guaranteed prediction.

An unauthenticated request to `/predict` should receive HTTP 401.

## 7. Frontend pages and features

The frontend includes or has been developed around:

- Main application/home page.
- About section.
- Sign-to-Text interface.
- Text-to-Sign vocabulary/lookup interface.
- Contact section/form UI.
- Login and signup page.
- Google sign-in entry point.
- User profile page.
- Camera controls and landmark visualisation.
- Prediction label and confidence display.
- Speech output control.

Some interface elements are still presentation-level or require a real service
integration. In particular, a contact form that only displays a local success
message does not send an email. A text-to-sign lookup that lists words does
not by itself generate sign videos or a signing avatar. These should only be
described as completed after their underlying functionality is connected.

## 8. Project folders and important files

The project has been developed with a structure similar to:

```text
ISL-Live-Translator/
│
├── .env
├── .env.example
├── .gitignore
├── package.json
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── auth.py
│   ├── db.py
│   ├── models/
│   └── .venv/
│
├── frontend/
│   ├── index.html
│   ├── login.html
│   ├── profile.html
│   ├── css/
│   │   ├── style.css
│   │   └── auth.css
│   ├── js/
│   │   ├── app.js
│   │   ├── camera.js
│   │   ├── recognition.js
│   │   └── profile.js
│   └── public/
│       └── models/
│           └── holistic_landmarker.task
│
├── dataset/
├── docs/
├── experiments/
├── models/
├── scripts/
├── tests/
└── trained_models/
```

This is a documentation map based on the files discussed during development.
Folder contents may change. Check the actual project directory before
assuming every optional folder or file is present.

## 9. Running the application locally

### 9.1 Start the backend first

Open CMD in the project root:

```cmd
cd /d "C:\\CODE_DRIVE\\DATA SCIENCE\\DATA SCIENCE PROEJCTS\\ISL-Live-Translator"
backend\\.venv\\Scripts\\activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Keep this terminal open.

### 9.2 Start the frontend second

Open a second CMD terminal in the project root:

```cmd
cd /d "C:\\CODE_DRIVE\\DATA SCIENCE\\DATA SCIENCE PROEJCTS\\ISL-Live-Translator"
npm run dev
```

Keep this terminal open.

### 9.3 Open the application

Visit:

`http://127.0.0.1:5173`

The backend should be available at:

`http://127.0.0.1:8000`

Stop each server with `Ctrl + C` in its own terminal.

For the quick-start version, see `RUN_PROJECT.txt` in the project root.

## 10. Environment and security notes

The project uses a root `.env` file for secrets and connection configuration.
The exact MongoDB environment variable name must be checked in `backend/db.py`.
Google OAuth variable names must match those read by `backend/auth.py`.

Typical configuration categories include:

- Session signing secret.
- MongoDB connection URI.
- Google OAuth client ID.
- Google OAuth client secret.
- Google OAuth redirect URI.

Never commit `.env` to source control. Keep `.env.example` free of real secrets.

Current local development uses HTTP and `https_only=False` for the session
cookie. A production deployment must use HTTPS, secure cookie settings,
restricted CORS origins, managed secrets, appropriate database permissions,
and production-grade error handling.

The frontend redirect to the login page is a user-interface gate. The
backend's authenticated `/predict` check is the important API access control.
For production, serve protected application pages through an authenticated
server or equivalent access-control layer as well.

## 11. Current progress summary

Based on the implementation completed so far:

- FastAPI backend starts and exposes health/status routes.
- The Attention-GRU model and preprocessing assets load on CPU.
- The webcam and MediaPipe landmark pipeline have been made operational.
- The frontend sends landmark sequences to the backend for prediction.
- The prediction API returns a label, confidence, and top-five results.
- Email/password signup and login have been implemented.
- Google OAuth login and callback have been configured and tested in local
  development.
- A profile page has been implemented.
- Session-based authentication is used by the frontend.
- The prediction endpoint has been updated to require an authenticated session.
- The login page has a custom-styled Google OAuth entry button.

These points describe the state reached during development; re-run the
application and tests before presenting them as a final release checklist.

## 12. Known limitations and next development steps

### Known limitations

1. Only 28 isolated sign classes are currently supported.
2. The current model does not perform continuous sentence-level ISL
   translation.
3. The dataset is small, so generalization to unseen signers needs further
   testing.
4. Confidence is a model probability, not a guarantee that the prediction is
   correct.
5. Text-to-sign needs a connected sign-media library or a validated avatar
   generation system for full functionality.
6. Contact form delivery needs a backend email/contact integration if actual
   messages are expected to be sent.
7. Production deployment and security hardening remain separate tasks.

### Suggested next steps

- Test all 28 classes with multiple signers and different environments.
- Record a confusion matrix and per-class precision, recall, and F1.
- Expand and balance the dataset with appropriate permissions and consent.
- Evaluate signer-independent performance.
- Improve confidence thresholds and add an explicit uncertain/unknown state.
- Develop continuous signing segmentation and sentence-level translation as
  a separate research milestone.
- Connect text-to-sign to licensed sign videos or a validated avatar.
- Add automated tests for authentication and prediction access control.
- Complete production deployment security, HTTPS, and privacy documentation.
- Add accessibility testing with members of the ISL community.

## 13. Responsible-use statement

IS-Setu is an academic/research prototype. It should not be presented as a
complete, universally accurate ISL interpreter. Sign languages have their
own grammar, regional variation, and context. A list of isolated English
labels cannot represent all of that complexity.

Any future dataset collection involving people should use informed consent,
appropriate privacy safeguards, and the dataset's permitted usage terms.
Evaluation and product claims should be transparent about the supported
vocabulary and measured limitations.

---

**End of documentation**
