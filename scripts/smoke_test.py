#!/usr/bin/env python3
"""
Live HTTP smoke test against the running Docker API (localhost:8000).
Tests all endpoints that can be exercised without a real OpenAI key.
"""
import sys
import time
import io
import httpx

BASE = "http://localhost:8000"
PASS = "✓"
FAIL = "✗"


def check(label: str, condition: bool, detail: str = ""):
    sym = PASS if condition else FAIL
    print(f"  {sym}  {label}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        sys.exit(1)


def minimal_pdf() -> bytes:
    """Return a tiny valid single-page PDF with embedded text."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
        b"/Resources<</Font<</F1 4 0 R>>>>"
        b"/Contents 5 0 R>>endobj\n"
        b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"5 0 obj<</Length 44>>\nstream\n"
        b"BT /F1 12 Tf 100 700 Td (DocuGPT smoke test) Tj ET\n"
        b"endstream\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000052 00000 n \n"
        b"0000000101 00000 n \n"
        b"0000000230 00000 n \n"
        b"0000000299 00000 n \n"
        b"trailer<</Size 6/Root 1 0 R>>\n"
        b"startxref\n395\n%%EOF"
    )


def main():
    client = httpx.Client(base_url=BASE, timeout=30)

    print("\n=== DocuGPT Smoke Test ===\n")

    # 1 — Health
    r = client.get("/health")
    check("Health endpoint", r.status_code == 200, r.text)

    # 2 — Create session
    r = client.post("/sessions", json={"doc_ids": [], "user_id": "smoke-test"})
    check("Create session (DB write)", r.status_code == 200)
    session = r.json()
    session_id = session["session_id"]
    token = session["token"]
    check("Session has token", len(token) > 20, f"token length={len(token)}")
    check("Session has expiry", "expires_at" in session)
    print(f"     session_id = {session_id}")

    # 3 — Session history (empty)
    r = client.get(f"/sessions/{session_id}/history")
    check("History endpoint (empty session)", r.status_code == 200)
    check("History is empty list", r.json() == [])

    # 4 — Upload PDF
    pdf_bytes = minimal_pdf()
    r = client.post(
        "/documents",
        data={"session_id": session_id, "user_id": "smoke-test"},
        files={"file": ("smoke.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    check("Upload PDF (MinIO + DB write)", r.status_code == 202, str(r.status_code))
    upload = r.json()
    doc_id = upload["doc_id"]
    check("Upload returns doc_id", bool(doc_id))
    check("Upload status is processing", upload["status"] == "processing")
    print(f"     doc_id = {doc_id}")

    # 5 — Poll document status (indexing runs in background; dummy key → "failed")
    print("     Polling indexing status", end="", flush=True)
    final_status = "processing"
    for _ in range(20):
        time.sleep(2)
        try:
            r = client.get(f"/documents/{doc_id}/status")
            if r.status_code == 200:
                final_status = r.json()["status"]
                if final_status in ("ready", "failed"):
                    break
        except Exception:
            # Server may momentarily drop connection during heavy background work
            pass
        print(".", end="", flush=True)
    print(f" → {final_status}")
    check(
        "Indexing completed (ready or failed — dummy key → failed is expected)",
        final_status in ("ready", "failed"),
        final_status,
    )

    # 6 — Chat with no docs attached (session.doc_ids still empty due to failed indexing)
    r = client.post("/chat", json={
        "session_id": session_id,
        "question": "What does this document say?",
        "stream": False,
    })
    check(
        "Chat with unindexed doc returns 400",
        r.status_code == 400,
        str(r.status_code),
    )

    # 7 — Eval not found for non-existent turn
    import uuid
    r = client.get(f"/eval/{uuid.uuid4()}")
    check("Eval GET for unknown turn returns 404", r.status_code == 404)

    # 8 — Upload validation: reject non-PDF
    r = client.post(
        "/documents",
        data={"session_id": session_id, "user_id": "smoke-test"},
        files={"file": ("doc.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    check("Upload rejects non-PDF", r.status_code == 400)

    # 9 — Invalid session upload
    r = client.post(
        "/documents",
        data={"session_id": str(uuid.uuid4()), "user_id": "smoke-test"},
        files={"file": ("x.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    check("Upload rejects unknown session (404)", r.status_code == 404)

    print("\n=== All smoke checks passed ===\n")


if __name__ == "__main__":
    main()
