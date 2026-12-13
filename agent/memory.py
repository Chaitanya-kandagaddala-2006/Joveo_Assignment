from datetime import datetime, timezone
import hashlib


MEMORY_NAMESPACE = ("joveo", "hiring_preferences")
USER_NAMESPACE = ("joveo", "user_preferences")

# Preferences remembered across runs, whatever the role or location.
PREFERENCE_KEYS = ["currency", "seniority", "work_mode", "employment_type", "country_code"]


def memory_key(request):
    """Create a stable key for an exact role and location combination."""
    role = str(request.get("role", "")).strip().casefold()
    location = str(request.get("location", "")).strip().casefold()

    identity = f"{role}|{location}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def retrieve_hiring_memory(store, request):
    """Retrieve preferences only for the same role and location."""
    if store is None:
        return None

    item = store.get(MEMORY_NAMESPACE, memory_key(request))

    if item is None:
        return None

    return item.value


def save_hiring_memory(store, request, run_id):
    """Persist reusable hiring preferences without storing job descriptions."""
    if store is None:
        return False

    key = memory_key(request)
    existing = store.get(MEMORY_NAMESPACE, key)

    previous = existing.value if existing else {}
    run_count = int(previous.get("run_count", 0)) + 1

    value = {
        "role": str(request.get("role", "")).strip(),
        "location": str(request.get("location", "")).strip(),
        "currency": request.get("currency", "INR"),
        "seniority": request.get("seniority"),
        "work_mode": request.get("work_mode"),
        "employment_type": request.get("employment_type"),
        "additional_details": request.get("additional_details"),
        "run_count": run_count,
        "last_run_id": run_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    store.put(MEMORY_NAMESPACE, key, value, index=False)

    return True


# ---------------------------------------------------------
# Per-user preferences (remembered across different searches)
# ---------------------------------------------------------

def _user_key(user_id):
    return str(user_id or "guest").strip().casefold() or "guest"


def load_user_preferences(store, user_id):
    """Return the saved profile for a user, or an empty dict. Never raises."""
    if store is None:
        return {}

    try:
        item = store.get(USER_NAMESPACE, _user_key(user_id))
        return dict(item.value) if item else {}
    except Exception:
        return {}


def save_user_preferences(store, user_id, request):
    """Save currency, seniority, work mode, employment type and recent searches."""
    if store is None:
        return False

    try:
        old = load_user_preferences(store, user_id)

        new = {
            key: request.get(key)
            for key in PREFERENCE_KEYS
            if request.get(key)
        }

        entry = f"{request.get('role')} | {request.get('location')}"
        history = [entry] + [
            item for item in old.get("recent_searches", []) if item != entry
        ]

        store.put(
            USER_NAMESPACE,
            _user_key(user_id),
            {
                **old,
                **new,
                "recent_searches": history[:5],
                "run_count": int(old.get("run_count", 0)) + 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            index=False,
        )
        return True
    except Exception:
        # Memory must never break a run.
        return False