"""RoadCare AI — Gradio UI with visualized YOLO road damage detections."""
from pathlib import Path
import inspect
import gradio as gr
from week9_core import DialogState, handle_turn, ROUTE_LABELS

TITLE = "RoadCare AI｜道路損壞多模態客服（教學展示）"
RESULTS_DIR = Path(__file__).resolve().parent / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_turn(message, image, method, concise, history, state):
    state = state or DialogState()
    history = history or []
    message = (message or "").strip()
    if not message and not image:
        return history, state, "請輸入文字或加入圖片。", "", None, None

    user_text = message or "（上傳道路照片）"
    history = history + [{"role": "user", "content": user_text + ("（附有道路照片）" if image else "")}]
    annotated = None
    try:
        reply, state, meta = handle_turn(message, state=state, method=method,
                                         image_path=image, concise=concise)
        # Only show a visualization for the image supplied in THIS turn.
        if image:
            candidate = getattr(state, "image_annotated_path", "")
            if candidate and Path(candidate).is_file():
                annotated = candidate
    except Exception as exc:
        reply = f"系統無法完成這次推論：{type(exc).__name__}: {str(exc)[:230]}。請確認模型、套件與設定。"
        meta = None

    history.append({"role": "assistant", "content": reply})
    category = ROUTE_LABELS.get(state.route, "尚未決定")
    detail = (f"**目前任務：** {category}  |  **主題：** {state.topic_id}  |  "
              f"**狀態：** {'待確認' if state.awaiting_confirmation else '已建立' if state.finalized else '資訊收集中'}")
    if meta and meta.latency_sec is not None:
        detail += f"  |  **分流耗時：** {meta.latency_sec:.2f}s"
    return history, state, detail, "", None, annotated


def reset():
    return [], DialogState(), "已建立新對話。", "", None, None


with gr.Blocks(title=TITLE) as ui:
    gr.Markdown("# 🛣️ RoadCare AI｜道路損壞通報助手")
    gr.Markdown("多輪記憶 × BLIP 圖片描述 × YOLO 損壞偵測 × 結構化分流。**案件只存本機，不會送至政府機關。**")
    chat_kwargs = {"label": "道路客服聊天室", "height": 480}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chat_kwargs["type"] = "messages"
    chat = gr.Chatbot(**chat_kwargs)
    state = gr.State(DialogState())
    info = gr.Markdown("準備開始：可上傳道路照片、通報坑洞或查詢案件進度。")

    with gr.Row():
        method = gr.Radio(["A", "B", "C", "D"], value="B",
                          label="分流實驗（A Prompt / B LoRA SFT / C Constrained / D Local System One）")
        concise = gr.Checkbox(value=True, label="簡短回答（UX）")

    textbox = gr.Textbox(label="輸入訊息", placeholder="例如：這張圖有什麼？或：我想報修這個坑洞", lines=2)
    with gr.Row():
        image = gr.Image(type="filepath", sources=["upload"], label="上傳道路照片（可選）", height=280)
        annotated = gr.Image(type="filepath", interactive=False,
                             label="YOLO 道路損壞偵測框（若有偵測結果）", height=280)

    with gr.Row():
        send = gr.Button("傳送", variant="primary")
        clear = gr.Button("新話題 / 清空")
    inputs = [textbox, image, method, concise, chat, state]
    outputs = [chat, state, info, textbox, image, annotated]
    send.click(run_turn, inputs, outputs)
    textbox.submit(run_turn, inputs, outputs)
    clear.click(reset, [], outputs)
    gr.Markdown("**說明：** 左側是原圖，右側為 YOLO 偵測框；未偵測到符合門檻的物件時右側留空。"
                "BLIP 是通用圖片描述模型，YOLO 偵測信心不等於實際正確率。")


if __name__ == "__main__":
    ui.launch(inbrowser=True, share=False, allowed_paths=[str(RESULTS_DIR)])
