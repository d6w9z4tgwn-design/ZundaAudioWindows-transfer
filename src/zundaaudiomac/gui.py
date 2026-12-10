import json
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from .config import load
from .realtime import resolve_device
from .voice_models import DEFAULT, registered


def scan_audio_devices():
    # PortAudio keeps a device list for the life of a process. A short-lived
    # scan also reflects headphones that were connected after the GUI opened.
    result = subprocess.run([sys.executable, "-m", "zundaaudiomac.cli", "devices", "--json"],
                            capture_output=True, encoding="utf-8", check=True, timeout=5)
    return json.loads(result.stdout)


def device_selection(listing, defaults, selected, configured, is_input):
    if not is_input:
        listing = [(i, d) for i, d in listing if "blackhole" not in d["name"].casefold()]
    channel_key = "max_input_channels" if is_input else "max_output_channels"
    choices = [f"{i} · {d['name']}" for i, d in listing if d[channel_key] >= 2]
    preferred = selected or configured
    try:
        index, device = resolve_device(preferred, is_input, listing=listing, default_ids=defaults)
    except ValueError:
        # Preserve a disconnected device so playback cannot silently move to
        # a different output. It can be restored by name when it reconnects.
        return choices, preferred or (choices[0] if choices else "")
    return choices, f"{index} · {device['name']}"


def show(default_config):
    default_config = default_config.expanduser().resolve()
    audio, _ = load(default_config)
    window = tk.Tk()
    window.title("ZundaAudioMac")
    window.minsize(640, 390)
    window.geometry("710x510")
    form = ttk.Frame(window, padding=18)
    form.pack(fill="both", expand=True)
    form.columnconfigure(1, weight=1)
    form.rowconfigure(10, weight=1)

    status = tk.StringVar(value="待機中")
    metrics = tk.StringVar(value="RTF —　遅延 —　メモリ —")
    queue_lines = queue.Queue()
    process = None
    closing = False
    settings = {}
    selectors = []
    voices = {}
    selected_voice = tk.StringVar()
    active_voice = tk.StringVar(value="使用中のRVCモデル —")

    def owner_config():
        return profiles[settings["profile"].get()]

    def load_choices(selected=DEFAULT):
        nonlocal voices
        _, config = load(owner_config())
        voices = {f"{voice.name} · {voice.rate // 1000} kHz" +
                  (f" · {voice.key[:7]}" if voice.key != DEFAULT else ""): voice.key
                  for voice in registered(config)}
        voice_box.configure(values=list(voices))
        selected_voice.set(next((name for name, key in voices.items() if key == selected), next(iter(voices))))

    def change_voice(_event=None):
        if process and process.poll() is None:
            key = voices[selected_voice.get()]
            try:
                process.stdin.write(key + "\n")
                process.stdin.flush()
            except (OSError, ValueError):
                log("RVC切り替え要求を送信できませんでした")
            else:
                status.set("次の処理窓でRVCを切り替えます")

    def import_voice():
        source = filedialog.askopenfilename(title="RVC 推論用モデルを選択", filetypes=[("RVC モデル", "*.pth")])
        if not source:
            return
        candidate = Path(source).with_suffix(".index")
        index = str(candidate) if candidate.is_file() else filedialog.askopenfilename(
            title="対応するFAISSインデックスを選択（任意。キャンセルで索引なし）",
            initialdir=str(candidate.parent), filetypes=[("FAISS インデックス", "*.index")])
        command = [sys.executable, "-u", "-m", "zundaaudiomac.cli", "--config", str(owner_config()),
                   "register-voice", source]
        if index:
            command.extend(("--index", index))
        add_button.state(["disabled"])
        status.set("RVCモデルを登録中")

        def worker():
            try:
                result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
                queue_lines.put(("registered", result.returncode, result.stdout, result.stderr))
            except OSError as error:
                queue_lines.put(("registered", 1, "", str(error)))

        threading.Thread(target=worker, daemon=True).start()

    profiles = {"ライブ": default_config}
    for name, filename in (("高品質", "quality.toml"), ("デュエット", "duet.toml")):
        path = default_config.with_name(filename)
        if path.is_file() and path != default_config:
            _, models = load(path)
            if all(file.is_file() for file in models.required_files()):
                profiles[name] = path

    def select(row, key, label, choices, default):
        ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        value = tk.StringVar(value=default)
        box = ttk.Combobox(form, state="readonly", values=choices, textvariable=value)
        box.grid(row=row, column=1, sticky="ew", pady=4)
        selectors.append(box)
        settings[key] = value
        return box

    device_boxes = {"input": select(0, "input", "入力", (), ""),
                    "output": select(1, "output", "再生先", (), "")}

    def refresh_audio():
        try:
            snapshot = scan_audio_devices()
        except (OSError, subprocess.SubprocessError, ValueError):
            status.set("オーディオデバイスの一覧を取得できませんでした")
            return None
        available = {}
        for key, box in device_boxes.items():
            choices, selected = device_selection(snapshot["devices"], snapshot["default"],
                                                 settings[key].get(), getattr(audio, key), key == "input")
            box.configure(values=choices)
            settings[key].set(selected)
            available[key] = choices
        return available

    for box in device_boxes.values():
        box.configure(postcommand=refresh_audio)
    refresh_audio()

    profile_box = select(2, "profile", "処理設定", tuple(profiles), "ライブ")
    select(3, "rate", "サンプルレート", ("48000", "44100"), str(audio.sample_rate))
    ttk.Label(form, text="RVCモデル").grid(row=4, column=0, sticky="w", pady=4)
    voice_frame = ttk.Frame(form)
    voice_frame.grid(row=4, column=1, sticky="ew", pady=4)
    voice_frame.columnconfigure(0, weight=1)
    voice_box = ttk.Combobox(voice_frame, state="readonly", textvariable=selected_voice)
    voice_box.grid(row=0, column=0, sticky="ew")
    voice_box.bind("<<ComboboxSelected>>", change_voice)
    add_button = ttk.Button(voice_frame, text="モデルを追加…", command=import_voice)
    add_button.grid(row=0, column=1, padx=(8, 0))
    ttk.Label(form, textvariable=active_voice).grid(row=5, columnspan=2, sticky="w")
    profile_box.bind("<<ComboboxSelected>>", lambda _: load_choices(voices.get(selected_voice.get(), DEFAULT)))
    load_choices()

    ttk.Label(
        form, text="入力デバイスとヘッドホンなどの再生先を選択してください。",
        wraplength=610,
    ).grid(row=6, columnspan=2, sticky="w", pady=(8, 10))
    buttons = ttk.Frame(form)
    buttons.grid(row=7, columnspan=2, sticky="ew")
    ttk.Label(form, textvariable=status).grid(row=8, columnspan=2, sticky="w", pady=(10, 0))
    ttk.Label(form, textvariable=metrics).grid(row=9, columnspan=2, sticky="w", pady=(2, 8))

    log_frame = ttk.Frame(form)
    log_frame.grid(row=10, columnspan=2, sticky="nsew")
    output = tk.Text(log_frame, height=8, wrap="word", state="disabled", padx=8, pady=6)
    scroll = ttk.Scrollbar(log_frame, command=output.yview)
    output.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    output.pack(fill="both", expand=True)

    def log(line):
        output.configure(state="normal")
        output.insert("end", line + "\n")
        if int(output.index("end-1c").split(".")[0]) > 500:
            output.delete("1.0", "101.0")
        output.see("end")
        output.configure(state="disabled")

    def collect(child):
        for line in child.stdout:
            queue_lines.put(line.rstrip())
        child.stdout.close()
        if child.stdin:
            child.stdin.close()
        queue_lines.put(child.wait())

    def start():
        nonlocal process
        available = refresh_audio()
        if available is None:
            return
        for key, label in (("input", "入力"), ("output", "再生先")):
            if settings[key].get() not in available[key]:
                status.set(f"{label}のデバイスを再接続するか、一覧から選び直してください")
                return
        config = profiles[settings["profile"].get()]
        command = [sys.executable, "-u", "-m", "zundaaudiomac.cli", "--config", str(config), "live",
                   "--input", settings["input"].get(), "--output", settings["output"].get(),
                   "--sample-rate", settings["rate"].get(), "--model", voices[selected_voice.get()],
                   "--control-stdin"]
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", start_new_session=True)
        except OSError as error:
            status.set(str(error))
            return
        active_voice.set("使用中のRVCモデル 読み込み中")
        status.set("モデルを読み込み中")
        metrics.set("RTF —　遅延 —　メモリ —")
        start_button.state(["disabled"])
        stop_button.state(["!disabled"])
        for selector in selectors:
            selector.configure(state="disabled")
        threading.Thread(target=collect, args=(process,), daemon=True).start()

    def stop():
        if process and process.poll() is None:
            status.set("停止中")
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            window.after(5000, finish_stop, process)

    def finish_stop(child):
        if child.poll() is None:
            child.terminate()

    def close():
        nonlocal closing
        closing = True
        if process:
            stop()
        else:
            window.destroy()

    latest = {}

    def update():
        nonlocal process
        while True:
            try:
                entry = queue_lines.get_nowait()
            except queue.Empty:
                break
            if isinstance(entry, tuple):
                _, code, stdout, stderr = entry
                add_button.state(["!disabled"])
                if code:
                    status.set("RVCモデルを登録できませんでした")
                    log(stderr.strip() or stdout.strip())
                else:
                    record = json.loads(stdout.strip().splitlines()[-1])
                    current = voices.get(selected_voice.get(), DEFAULT)
                    load_choices(current if process else record["registered_voice"])
                    status.set(f"登録しました · {record['name']}")
                continue
            if isinstance(entry, int):
                process = None
                active_voice.set("使用中のRVCモデル —")
                if closing:
                    window.destroy()
                    return
                status.set("停止しました" if entry in (0, 130, -2, -15) else "エラーで停止しました")
                start_button.state(["!disabled"])
                stop_button.state(["disabled"])
                for selector in selectors:
                    selector.configure(state="readonly")
                latest.clear()
                continue
            if entry.startswith("{"):
                try:
                    record = json.loads(entry)
                except json.JSONDecodeError:
                    log(entry)
                else:
                    if "voice_error" in record:
                        status.set("RVCを切り替えられませんでした")
                        log(record["voice_error"])
                        label = next((name for name, key in voices.items() if key == record["active_voice"]), None)
                        if label:
                            selected_voice.set(label)
                    elif "active_voice_name" in record:
                        active_voice.set(f"使用中のRVCモデル · {record['active_voice_name']}")
                        status.set("変換中")
                    else:
                        latest.update(record)
                    lag = latest.get("latency_s")
                    latency = "—" if lag is None else f"{lag:.2f}秒"
                    metrics.set(f"RTF {latest.get('rtf', '—')}　遅延 {latency}　"
                                f"メモリ {latest.get('rss_mib', '—')} MiB　"
                                f"欠損 {latest.get('output_missing_frames', 0)} フレーム")
                    log(entry)
                continue
            if entry.startswith("録音・変換"):
                status.set("変換中")
            if entry:
                log(entry)
        window.after(150, update)

    start_button = ttk.Button(buttons, text="変換を開始", command=start)
    start_button.pack(side="left")
    stop_button = ttk.Button(buttons, text="停止", command=stop, state="disabled")
    stop_button.pack(side="left", padx=8)
    window.protocol("WM_DELETE_WINDOW", close)
    window.after(150, update)
    window.mainloop()
