
const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

async function loadProfile() {
    const loading = $("profileLoading");
    const content = $("profileContent");
    const errorBox = $("profileError");

    try {
        const response = await fetch(`${API_BASE}/api/me`, {
            method: "GET",
            credentials: "include"
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const data = await response.json();

        if (!data.authenticated || !data.user) {
            window.location.replace("/login.html");
            return;
        }

        const user = data.user;
        const name = user.name || "IS-Setu User";
        const email = user.email || "Email unavailable";

        $("profileName").textContent = name;
        $("profileEmail").textContent = email;
        $("detailName").textContent = name;
        $("detailEmail").textContent = email;

        const avatar = $("profileAvatar");

        if (user.picture) {
            const image = document.createElement("img");
            image.src = user.picture;
            image.alt = "Profile picture";
            image.onerror = () => {
                avatar.textContent = name.charAt(0).toUpperCase();
            };
            avatar.replaceChildren(image);
        } else {
            avatar.textContent = name.charAt(0).toUpperCase();
        }

        loading.hidden = true;
        content.hidden = false;

    } catch (error) {
        console.error("Profile loading error:", error);
        loading.hidden = true;
        errorBox.textContent =
            "Unable to load your profile. Please check that the backend is running and try again.";
        errorBox.hidden = false;
    }
}

async function logout() {
    const button = $("logoutButton");
    button.disabled = true;
    button.textContent = "Logging out...";

    // The backend clears the session and redirects to the frontend.
    window.location.href = `${API_BASE}/auth/logout`;
}

document.addEventListener("DOMContentLoaded", () => {
    $("logoutButton").addEventListener("click", logout);
    loadProfile();
});
