
/* ==========================================================
   IS-Setu | Main application controller
   Navigation, authentication UI, text lookup and contact UI
   ========================================================== */

const API_BASE = "http://127.0.0.1:8000";

// Hide the application until authentication is verified.
document.documentElement.style.visibility = "hidden";

// ---------- DOM helpers ----------

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => document.querySelectorAll(selector);

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}

// ---------- Navigation ----------

function navigateTo(viewName, updateHistory = true) {
    const validViews = [
        "home",
        "about",
        "sign-to-text",
        "text-to-sign",
        "contact"
    ];

    const view = validViews.includes(viewName) ? viewName : "home";

    $$("[data-view]").forEach(section => {
        section.hidden = section.dataset.view !== view;
    });

    $$("nav.menu a").forEach(link => {
        const active = link.dataset.r === view;
        link.classList.toggle("active", active);

        if (active) {
            link.setAttribute("aria-current", "page");
        } else {
            link.removeAttribute("aria-current");
        }
    });

    if (updateHistory && location.hash !== `#${view}`) {
        history.pushState({ view }, "", `#${view}`);
    }

    window.scrollTo({ top: 0, behavior: "smooth" });
}

function initializeNavigation() {
    // Navigate using all internal page links.
    document.addEventListener("click", event => {
        const link = event.target.closest('a[href^="#"]');

        if (!link) return;

        const target = link.getAttribute("href").slice(1);

        if (!target) return;

        const section = document.querySelector(
            `[data-view="${target}"]`
        );

        if (section) {
            event.preventDefault();
            navigateTo(target);
        }
    });

    // Handle browser back/forward.
    window.addEventListener("popstate", () => {
        navigateTo(location.hash.slice(1), false);
    });

    window.addEventListener("hashchange", () => {
        navigateTo(location.hash.slice(1), false);
    });

    navigateTo(location.hash.slice(1) || "home", false);
}

// ---------- Sign-in modal ----------

function initializeLoginModal() {
    const modal = $("#loginModal");
    const signinButton = $("#signinBtn");
    const cancelButton = $("#modalCancel");

    if (!modal) return;

    function openModal() {
        modal.hidden = false;
        cancelButton?.focus();
    }

    function closeModal() {
        modal.hidden = true;
        signinButton?.focus();
    }

    signinButton?.addEventListener("click", event => {
        // Keep the user on the current page and open the modal.
        event.preventDefault();
        openModal();
    });

    cancelButton?.addEventListener("click", closeModal);

    modal.addEventListener("click", event => {
        if (event.target === modal) {
            closeModal();
        }
    });

    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && !modal.hidden) {
            closeModal();
        }
    });

    // Handle Google/email login links.
    modal.querySelectorAll('a[href]').forEach(link => {
        link.addEventListener("click", () => {
            closeModal();
        });
    });

    // Display login callback result.
    const params = new URLSearchParams(location.search);
    const loginResult = params.get("login");
    const message = $("#loginMsg");

    if (message && loginResult === "success") {
        message.textContent = "You have successfully signed in.";
        history.replaceState({}, "", location.pathname + location.hash);
    } else if (message && loginResult === "failed") {
        message.textContent =
            "Google sign-in could not be completed. Please try again.";
        openModal();
        history.replaceState({}, "", location.pathname + location.hash);
    }
}

// ---------- Authentication status ----------

async function loadAuthenticationStatus() {
    const signin = $("#signinBtn");
    const profile = $("#profileLink");
    const logout = $("#logoutLink");

    try {
        const response = await fetch(`${API_BASE}/api/me`, {
            method: "GET",
            credentials: "include"
        });

        if (!response.ok) {
            throw new Error(`Authentication request failed: ${response.status}`);
        }

        const data = await response.json();
        const authenticated = Boolean(data.authenticated && data.user);

        if (!authenticated) {
            window.location.replace("/login.html");
            return false;
        }

        if (signin) signin.hidden = true;
        if (profile) profile.hidden = false;
        if (logout) logout.hidden = false;

        console.log("Authenticated as:", data.user.name);

        return true;

    } catch (error) {
        console.error("Authentication verification failed:", error);
        window.location.replace("/login.html");
        return false;
    }
}

// ---------- Text-to-sign word lookup ----------

// These are the classes supported by the current recognition model.
// Actual sign videos or animations must be added separately.

const SUPPORTED_SIGNS = [
    "drink",
    "eat",
    "father",
    "food",
    "friend",
    "go",
    "he",
    "hello",
    "help",
    "hospital",
    "market",
    "mother",
    "no",
    "please",
    "school",
    "she",
    "sister",
    "sit",
    "student",
    "tea",
    "teacher",
    "thank you",
    "today",
    "water",
    "what",
    "where",
    "yes",
    "you"
];

function initializeTextToSign() {
    const input = $("#txt");
    const button = $("#showSigns");
    const output = $("#signOut");

    if (!input || !button || !output) return;

    function displaySigns() {
        const words = input.value
            .toLowerCase()
            .trim()
            .split(/\s+/)
            .filter(Boolean);

        if (!words.length) {
            output.innerHTML =
                '<p class="hint">Please enter some text first.</p>';
            input.focus();
            return;
        }

        // Match individual words and supported phrases.
        const normalized = input.value.toLowerCase().trim();
        const matched = [];
        const unmatched = [];

        if (normalized.includes("thank you")) {
            matched.push("thank you");
        }

        const remainingWords = words.filter(word => word !== "thank");

        remainingWords.forEach(word => {
            if (SUPPORTED_SIGNS.includes(word)) {
                if (!matched.includes(word)) matched.push(word);
            } else if (!unmatched.includes(word)) {
                unmatched.push(word);
            }
        });

        if (!matched.length) {
            output.innerHTML = `
                <div class="note">
                    <p>No supported sign words were found in your text.</p>
                    <p>Try: hello, thank you, water, help or school.</p>
                </div>
            `;
            return;
        }

        output.innerHTML = `
            <h3>Supported words found</h3>
            <div class="steps" style="grid-template-columns: repeat(2,minmax(0,1fr)); margin-top:16px;">
                ${matched.map(word => `
                    <div class="card">
                        <h3>${escapeHTML(word)}</h3>
                        <p>Supported ISL model vocabulary</p>
                        <p class="hint">Sign demonstration media is not connected yet.</p>
                    </div>
                `).join("")}
            </div>
            ${unmatched.length ? `
                <div class="note">
                    <p><strong>Not currently supported:</strong>
                    ${unmatched.map(escapeHTML).join(", ")}</p>
                </div>
            ` : ""}
        `;
    }

    button.addEventListener("click", displaySigns);

    input.addEventListener("keydown", event => {
        if (event.ctrlKey && event.key === "Enter") {
            displaySigns();
        }
    });
}

// ---------- Contact form ----------

function initializeContactForm() {
    const form = $("#contactForm");
    const thanks = $("#thanks");

    if (!form || !thanks) return;

    form.addEventListener("submit", event => {
        event.preventDefault();

        if (!form.reportValidity()) return;

        // No contact API/email destination is currently configured.
        // Do not falsely claim that a message has been delivered.

        thanks.hidden = false;
        thanks.textContent =
            "Your details are valid. Message delivery is not connected yet.";

        thanks.style.color = "var(--ink)";
    });
}

// ---------- Application startup ----------
// ---------- Application startup ----------

document.addEventListener("DOMContentLoaded", async () => {
    console.log("Checking IS-Setu authentication...");

    const authenticated = await loadAuthenticationStatus();

    if (!authenticated) {
        return;
    }

    // Only initialize application features after authentication.
    initializeNavigation();
    initializeLoginModal();
    initializeTextToSign();
    initializeContactForm();

    document.documentElement.style.visibility = "visible";

    console.log("IS-Setu application initialized.");
});
