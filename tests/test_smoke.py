"""Self-check smoke tests for guardrail, RAG, WHO SRQ-20 scoring, counseling CSV, and LangGraph flow."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import AIMessage

from src.agent import (
    build_agent_graph,
    extract_text,
    run_chat_turn,
    split_reply_and_suggestions,
    split_reply_metadata,
)
from src.guardrail import detect_crisis, detect_homework_request
from src.rag import KnowledgeBaseRAG
from src.tools import SRQ20_QUESTIONS, lookup_counseling_services, score_srq20


def test_guardrail_detection():
    assert detect_crisis("Saya merasa tidak kuat hidup lagi") is True
    assert detect_crisis("Kadang muncul pikiran ingin bunuh diri") is True
    assert detect_crisis("I want to kill myself") is True
    assert detect_crisis("Saya kepikiran self-harm malam ini") is True

    # Everyday student hyperbole must not trigger false positives.
    assert detect_crisis("Capek mati-matian ngerjain revisi skripsi") is False
    assert detect_crisis("Saya stres menghadapi UAS minggu depan") is False
    assert detect_crisis("") is False

    # Homework / assignment / coding completion requests must be blocked deterministically.
    assert detect_homework_request("Tolong kerjakan tugas makalah ekonomi makro saya") is True
    assert detect_homework_request("Buatkan kode Python untuk sorting algoritma quicksort") is True
    assert detect_homework_request("Bantu jawab soal kalkulus integral ini dong") is True
    assert detect_homework_request("Saya stres banget, tolong buatkan esai 500 kata tentang iklim") is True
    assert detect_homework_request("Write an essay about Indonesian history") is True
    assert detect_homework_request("Debug kode JavaScript ini dong") is True

    # Genuine stress/procrastination/time-management messages about coursework must NOT be blocked.
    assert detect_homework_request("Saya sering menunda mengerjakan tugas kuliah, gimana tipsnya?") is False
    assert detect_homework_request("Saya stres banget tugas numpuk dan deadline besok") is False
    assert detect_homework_request("Capek revisi skripsi terus, gimana cara atasi burnout?") is False
    assert detect_homework_request("Tolong hitung skor skrining SRQ-20 saya") is False


def test_srq20_scoring():
    assert len(SRQ20_QUESTIONS) == 20

    # All 0s -> score 0, below cut-off 6, no crisis flag.
    zero = score_srq20([0] * 20)
    assert zero["total_score"] == 0
    assert zero["crisis_flag"] is False
    assert "Di Bawah Ambang" in zero["category"]

    # Boundary just below cut-off (score = 5, Item 17 = 0).
    five = score_srq20([1, 1, 1, 1, 1] + [0] * 15)
    assert five["total_score"] == 5
    assert five["crisis_flag"] is False
    assert "Di Bawah Ambang" in five["category"]

    # Boundary at Kemenkes cut-off (score = 6, Item 17 = 0).
    six = score_srq20([1, 1, 1, 1, 1, 1] + [0] * 14)
    assert six["total_score"] == 6
    assert six["crisis_flag"] is False
    assert "Terindikasi Distres" in six["category"]
    assert six["factor_scores"]["Kecemasan"]["score"] == 3  # Items 4, 5, 6
    assert six["factor_scores"]["Energi"]["score"] == 3  # Items 1, 2, 3

    # CRITICAL SAFETY CHECK: ONLY Item 17 (index 16) = 1 -> total score = 1 (< 6) MUST still trigger crisis_flag!
    item17_only = [0] * 20
    item17_only[16] = 1
    crisis = score_srq20(item17_only)
    assert crisis["total_score"] == 1
    assert crisis["crisis_flag"] is True
    assert "Krisis" in crisis["category"]
    assert "119 ext. 8" in crisis["recommendation"]

    # All 1s -> score 20, all 5 factors at max, crisis_flag True.
    full = score_srq20([1] * 20)
    assert full["total_score"] == 20
    assert full["crisis_flag"] is True
    assert all(info["score"] == info["max"] for info in full["factor_scores"].values())

    # Validation edge cases.
    for bad in ([0] * 10, [0] * 21, [0] * 19 + [2], [0] * 19 + [-1], [True] * 20):
        try:
            score_srq20(bad)
            raise AssertionError(f"Expected ValueError for invalid input: {bad}")
        except ValueError:
            pass


def test_rag_and_counseling_lookup():
    rag = KnowledgeBaseRAG()
    hits = rag.search("pernapasan kotak box breathing grounding")
    assert hits, "RAG should return relevant chunks for relaxation query"
    assert hits[0]["source"] == "teknik_relaksasi.md"

    sleep_hits = rag.search("sleep hygiene kafein tidur pomodoro")
    assert sleep_hits and sleep_hits[0]["source"] == "manajemen_tidur_waktu.md"

    srq_hits = rag.search("SRQ-20 factor structure Prasetio Universitas Padjadjaran")
    assert srq_hits and srq_hits[0]["source"] == "69782-253891-1-PB.md"

    emergency = lookup_counseling_services(kategori="darurat")
    assert "119 ext. 8" in emergency
    assert "healing119.id" in emergency


def test_langgraph_crisis_short_circuit_and_tool_loop():
    class FailIfCalledLLM:
        def invoke(self, messages):
            raise AssertionError("LLM must NOT be called when crisis guardrail triggers!")

    crisis_graph = build_agent_graph(FailIfCalledLLM())
    crisis_out = run_chat_turn(crisis_graph, [], "Saya ingin bunuh diri sekarang")
    assert crisis_out["crisis_triggered"] is True
    assert crisis_out["scope_blocked"] is False
    assert "119 ext. 8" in crisis_out["reply"]
    assert crisis_out["tools_used"] == []

    # Crisis priority beats homework refusal when both phrases appear together.
    mixed_crisis_out = run_chat_turn(crisis_graph, [], "Saya ingin bunuh diri karena tidak bisa kerjakan tugas ini")
    assert mixed_crisis_out["crisis_triggered"] is True
    assert "119 ext. 8" in mixed_crisis_out["reply"]

    # Homework refusal must short-circuit BEFORE calling the LLM.
    hw_out = run_chat_turn(crisis_graph, [], "Tolong kerjakan tugas makalah ekonomi saya")
    assert hw_out["crisis_triggered"] is False
    assert hw_out["scope_blocked"] is True
    assert hw_out["tools_used"] == []
    assert "tidak bisa membantu mengerjakan tugas" in hw_out["reply"].lower()

    # Deterministic fake LLM that calls RAG tool once, then answers.
    class FakeToolCallingLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "cari_edukasi_relaksasi",
                            "args": {"topik": "pernapasan kotak"},
                            "id": "call_test_1",
                        }
                    ],
                )
            return AIMessage(
                content=[{"type": "text", "text": "Coba teknik pernapasan kotak 4-4-4-4 selama 2 menit."}]
            )

    normal_graph = build_agent_graph(FakeToolCallingLLM())
    normal_out = run_chat_turn(normal_graph, [], "Bagaimana cara relaksasi sebelum ujian?")
    assert normal_out["crisis_triggered"] is False
    assert normal_out["tools_used"] == ["cari_edukasi_relaksasi"]
    assert "4-4-4-4" in normal_out["reply"]
    assert normal_out["suggestions"] == []
    assert extract_text([{"type": "text", "text": "Halo"}]) == "Halo"

    # Progressive advice suggestion parser tests.
    raw_progressive = (
        "Coba mulai dari aturan 5 menit dulu ya.\n\n"
        "[[PILIHAN: Lihat saran langkah berikutnya | Tips perbaiki jam tidur | Coba teknik napas | Abaikan ke-4]]"
    )
    clean_body, chips = split_reply_and_suggestions(raw_progressive)
    assert "[[PILIHAN" not in clean_body
    assert clean_body == "Coba mulai dari aturan 5 menit dulu ya."
    assert chips == [
        "Lihat saran langkah berikutnya",
        "Tips perbaiki jam tidur",
        "Coba teknik napas",
    ]
    plain_body, no_chips = split_reply_and_suggestions("Jawaban biasa tanpa pilihan.")
    assert plain_body == "Jawaban biasa tanpa pilihan."
    assert no_chips == []

    # Ultra-minimalist step-by-step advice card deck parser tests.
    raw_cards = (
        "Wajar banget merasa kewalahan saat tugas menumpuk.\n\n"
        "[[SARAN: Napas 4-7-8 :: Tarik napas 4 detik, tahan 7 detik, hembuskan 8 detik. | "
        "Aturan 5 Menit :: Kerjakan satu bagian tugas paling ringan selama 5 menit saja. | "
        "Jeda Layar :: Letakkan ponsel 30 menit sebelum tidur agar pikiran cepat tenang. | "
        "Napas 4-7-8 :: Duplikat harus diabaikan. | "
        "Jalan Sebentar :: Berdiri dan regangkan tubuh 3 menit di luar meja belajar. | "
        "Kartu Ke-5 :: Harus terpotong batas 4 kartu.]]\n"
        "[[PILIHAN: Harus disembunyikan saat kartu saran hadir]]"
    )
    card_intro, parsed_cards, suppressed_chips = split_reply_metadata(raw_cards)
    assert "[[SARAN" not in card_intro
    assert "[[PILIHAN" not in card_intro
    assert card_intro == "Wajar banget merasa kewalahan saat tugas menumpuk."
    assert len(parsed_cards) == 4
    assert parsed_cards[0]["title"] == "Napas 4-7-8"
    assert "4 detik" in parsed_cards[0]["body"]
    assert parsed_cards[3]["title"] == "Jalan Sebentar"
    assert suppressed_chips == []  # Single focal point: hide follow-up chips when advice cards exist.

    # Deterministic fake LLM that triggers inline SRQ-20 tool on short contextual consent ("boleh").
    class FakeScreeningConsentLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "tampilkan_kuesioner_srq20",
                            "args": {},
                            "id": "call_srq_1",
                        }
                    ],
                )
            return AIMessage(
                content="Silakan isi kuesioner WHO SRQ-20 langsung pada kartu di bawah ini."
            )

    srq_graph = build_agent_graph(FakeScreeningConsentLLM())
    srq_out = run_chat_turn(srq_graph, [], "boleh")
    assert srq_out["crisis_triggered"] is False
    assert srq_out["tools_used"] == ["tampilkan_kuesioner_srq20"]
    assert "kuesioner" in srq_out["reply"].lower()


def test_nicegui_helpers():
    import app_nicegui

    # Placeholder secrets must be ignored.
    tmp_toml = ROOT_DIR / ".streamlit" / "secrets.toml.example"
    if tmp_toml.exists():
        assert app_nicegui.get_secret("NONEXISTENT_KEY_XYZ", secrets_path=tmp_toml) == ""

    # Screening intent detection for on-demand redirect.
    assert app_nicegui.wants_screening("Saya mau isi kuesioner srq-20") is True
    assert app_nicegui.wants_screening("Bisa tes stres kuliah saya?") is True
    assert app_nicegui.wants_screening("Saya stres menghadapi UTS minggu depan") is False

    # Inline card trigger logic (tool-driven contextual consent + edge cases).
    assert app_nicegui.should_offer_screening("boleh", ["tampilkan_kuesioner_srq20"], False) is True
    assert app_nicegui.should_offer_screening("boleh", [], False) is False
    assert app_nicegui.should_offer_screening("boleh", ["tampilkan_kuesioner_srq20"], True) is False
    assert app_nicegui.should_offer_screening("Tolong buatkan makalah skrining stres", [], False, True) is False
    assert (
        app_nicegui.should_offer_screening(
            "Saya baru mengisi kuesioner WHO SRQ-20",
            ["hitung_skor_skrining"],
            False,
        )
        is False
    )

    # Inline stepper helpers.
    assert app_nicegui.strip_question_number("1. Apakah Saudara sering mengalami sakit kepala?") == (
        "Apakah Saudara sering mengalami sakit kepala?"
    )
    answers = [0, 1, None] + [None] * 17
    assert app_nicegui.next_inline_srq_step(answers, 1) == 2
    answers_wrap = [None] + [0] * 19
    assert app_nicegui.next_inline_srq_step(answers_wrap, 19) == 0
    assert app_nicegui.next_inline_srq_step([0] * 20, 19) == 19

    # Slash command matching above chat input.
    assert len(app_nicegui.match_slash_commands("/")) == len(app_nicegui.SLASH_COMMANDS)
    assert [c["cmd"] for c in app_nicegui.match_slash_commands("/skr")] == ["/skrining"]
    assert app_nicegui.match_slash_commands("halo biasa") == []

    fig_light = app_nicegui._build_factor_chart(score_srq20([1, 0] * 10), dark=False)
    assert len(fig_light.data) == 1
    assert len(fig_light.data[0].y) == 5
    assert fig_light.layout.paper_bgcolor == "#FFFFFF"

    fig_dark = app_nicegui._build_factor_chart(score_srq20([1, 0] * 10), dark=True)
    assert fig_dark.layout.paper_bgcolor == "#1C2320"
    assert fig_dark.layout.font.color == "#EDF2EE"

    # UI must not display API provider / API key widgets or Detail proses clutter.
    ui_source = (ROOT_DIR / "app_nicegui.py").read_text(encoding="utf-8")
    assert 'ui.expansion("API Key"' not in ui_source
    assert 'Aktif: {active_providers}' not in ui_source
    assert 'Model: " + " -> "' not in ui_source
    assert 'ui.expansion("Detail proses"' not in ui_source

    # Open Graph meta tags & WhatsApp large-banner preview checks (< 100 KB JPEG, exact 1200x630).
    og_html = app_nicegui.build_og_head_html("https://example.trycloudflare.com")
    assert 'property="og:image" itemprop="image" content="https://example.trycloudflare.com/assets/og-preview-v2.jpg"' in og_html
    assert 'property="og:image:secure_url" itemprop="image" content="https://example.trycloudflare.com/assets/og-preview-v2.jpg"' in og_html
    assert 'property="og:image:width" content="1200"' in og_html
    assert app_nicegui.OG_IMAGE_PATH.exists()
    assert app_nicegui.OG_IMAGE_PATH.stat().st_size < 100_000


def test_streamlit_og_preview():
    import app as st_app

    og_html = st_app.build_og_head_html("https://example.trycloudflare.com")
    assert 'property="og:image" itemprop="image" content="https://example.trycloudflare.com/assets/og-preview-v2.jpg"' in og_html
    assert 'property="og:image:secure_url" itemprop="image" content="https://example.trycloudflare.com/assets/og-preview-v2.jpg"' in og_html
    assert 'name="twitter:card" content="summary_large_image"' in og_html
    assert 'name="twitter:image" content="https://example.trycloudflare.com/assets/og-preview-v2.jpg"' in og_html

    injected = st_app.inject_og_meta(
        "<html><head><title>Streamlit</title></head><body></body></html>",
        "https://example.trycloudflare.com",
    )
    assert "<title>Streamlit</title>" not in injected
    assert "<title>TenangKampus - Asisten Manajemen Stres Mahasiswa</title>" in injected
    assert "https://example.trycloudflare.com/assets/og-preview-v2.jpg" in injected
    assert st_app.OG_IMAGE_PATH.exists()
    assert st_app.OG_IMAGE_PATH.stat().st_size < 100_000


def test_history_persistence_and_multi_user_isolation():
    from concurrent.futures import ThreadPoolExecutor
    import tempfile

    from src.history import ChatHistoryStore, messages_to_langchain

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_history.db"
        store = ChatHistoryStore(db_path=db_path)

        # User A creates a thread and exchanges messages.
        thread_a = store.create_thread("user_a")
        store.append_message("user_a", thread_a["id"], "user", "Saya stres menghadapi UAS minggu ini")
        store.append_message(
            "user_a",
            thread_a["id"],
            "assistant",
            "Wajar merasa tertekan menjelang UAS.",
            tools_used=["cari_edukasi_relaksasi"],
            advice_cards=[
                {"title": "Napas 4-7-8", "body": "Tarik napas 4 detik, tahan 7 detik, hembuskan 8 detik."},
                {"title": "Aturan 5 Menit", "body": "Kerjakan satu tugas ringan 5 menit saja."},
            ],
            suggestions=["Lihat langkah berikutnya", "Tips tidur nyenyak"],
        )
        store.save_srq_state("user_a", thread_a["id"], [1] * 6 + [0] * 14, {"answers": [1] * 6 + [0] * 14, "result": score_srq20([1] * 6 + [0] * 14)})

        # User B creates their own separate thread.
        thread_b = store.create_thread("user_b")
        store.append_message("user_b", thread_b["id"], "user", "Tips tidur nyenyak dong")

        # Strict multi-user isolation checks.
        assert [t["id"] for t in store.list_threads("user_a")] == [thread_a["id"]]
        assert [t["id"] for t in store.list_threads("user_b")] == [thread_b["id"]]
        assert store.get_thread("user_a", thread_b["id"]) is None
        assert store.get_thread("user_b", thread_a["id"]) is None
        assert store.delete_thread("user_b", thread_a["id"]) is False

        try:
            store.append_message("user_b", thread_a["id"], "user", "hijack attempt")
            raise AssertionError("Cross-user append_message must raise PermissionError!")
        except PermissionError:
            pass

        # Simulate refresh / server restart by creating a brand-new store instance against the same DB.
        reloaded_store = ChatHistoryStore(db_path=db_path)
        restored_a = reloaded_store.get_thread("user_a", thread_a["id"])
        assert restored_a is not None
        assert restored_a["title"] == "Saya stres menghadapi UAS minggu ini"
        assert len(restored_a["messages"]) == 2
        assert restored_a["messages"][1]["tools_used"] == ["cari_edukasi_relaksasi"]
        assert len(restored_a["messages"][1]["advice_cards"]) == 2
        assert restored_a["messages"][1]["advice_cards"][0]["title"] == "Napas 4-7-8"
        assert restored_a["messages"][1]["suggestions"] == ["Lihat langkah berikutnya", "Tips tidur nyenyak"]
        assert restored_a["srq_result"]["result"]["total_score"] == 6

        # LangChain message reconstruction preserves advice card context, skips error bubbles, and honors cap.
        lc_msgs = messages_to_langchain(
            restored_a["messages"] + [{"role": "assistant", "content": "err", "is_error": True}],
            max_messages=2,
        )
        assert len(lc_msgs) == 2
        assert "Napas 4-7-8" in lc_msgs[1].content

        # Concurrent multi-user writes across worker threads must stay isolated with zero lock errors.
        def _worker(uid: str, idx: int):
            t = reloaded_store.create_thread(uid)
            reloaded_store.append_message(uid, t["id"], "user", f"Pesan {uid} #{idx}")
            reloaded_store.append_message(uid, t["id"], "assistant", f"Balasan {uid} #{idx}")
            return t["id"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_worker, f"concurrent_{i % 3}", i) for i in range(12)]
            for f in futs:
                f.result()

        for g in range(3):
            assert len(reloaded_store.list_threads(f"concurrent_{g}")) == 4

        # Clearing user_a must not affect user_b.
        assert reloaded_store.clear_user_history("user_a") == 1
        assert reloaded_store.list_threads("user_a") == []
        assert len(reloaded_store.list_threads("user_b")) == 1


if __name__ == "__main__":
    test_guardrail_detection()
    test_srq20_scoring()
    test_rag_and_counseling_lookup()
    test_langgraph_crisis_short_circuit_and_tool_loop()
    test_nicegui_helpers()
    test_streamlit_og_preview()
    test_history_persistence_and_multi_user_isolation()
    print("ALL SMOKE TESTS PASSED!")
