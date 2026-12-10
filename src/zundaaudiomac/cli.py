import argparse
from dataclasses import replace
import json
import logging
import math
import os
from pathlib import Path
import sys


def main(argv=None):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TQDM_DISABLE", "1")
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(prog="zundaaudiomac", description="Macの再生音・音声ファイルをローカルで歌声変換")
    parser.add_argument("--config", type=Path, default=project / "config/live.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    device_parser = commands.add_parser("devices", help="CoreAudio デバイスを表示")
    device_parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("doctor", help="実行環境・モデルを確認")
    commands.add_parser("gui", help="設定と動作状況を表示")
    live_parser = commands.add_parser("live", help="BlackHoleから取り込んで変換・再生")
    live_parser.add_argument("--input", help="入力デバイス名またはID")
    live_parser.add_argument("--output", help="出力デバイス名またはID")
    live_parser.add_argument("--sample-rate", type=int, choices=(44100, 48000))
    live_parser.add_argument("--model", default="zundamon", help="登録済みRVCモデルID")
    live_parser.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    registry = commands.add_parser("register-voice", help="RVC .pth と任意の .index を登録")
    registry.add_argument("source", type=Path)
    registry.add_argument("--index", type=Path)
    commands.add_parser("spotify-track", help="再生中のSpotify曲IDを表示")
    song = commands.add_parser("register-song-range", help="Spotifyの曲IDと歌唱音域を紐づける")
    song.add_argument("track", help="Spotify曲IDまたは共有URL")
    source = song.add_mutually_exclusive_group(required=True)
    source.add_argument("--range", nargs=2, metavar=("LOW", "HIGH"), help="音域を G3 C5 のように指定")
    source.add_argument("--vocals", type=Path, help="全曲の歌声だけを含むローカル音源")
    render_parser = commands.add_parser("render", help="音声ファイルを変換してWAVに保存")
    render_parser.add_argument("source", type=Path)
    render_parser.add_argument("target", type=Path)
    render_parser.add_argument("--seconds", type=float)
    render_parser.add_argument("--model", default="zundamon", help="登録済みRVCモデルID")
    score_parser = commands.add_parser("score", help="時間を揃えた音声のSDRとSI-SDRを計算")
    score_parser.add_argument("estimate", type=Path)
    score_parser.add_argument("reference", type=Path)
    score_parser.add_argument("--vocal-reference", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "devices":
            from .realtime import devices, sd

            listing = devices()
            if args.json:
                print(json.dumps({"devices": listing, "default": list(sd.default.device)}, ensure_ascii=False))
            else:
                for i, device in listing:
                    print(f"{i}  {device['name']}  入力 {device['max_input_channels']} / 出力 {device['max_output_channels']}")
            return 0
        if args.command == "score":
            from .offline import scores

            print(json.dumps(scores(args.estimate, args.reference, args.vocal_reference), ensure_ascii=False, indent=2))
            return 0
        if args.command == "gui":
            from .gui import show

            show(args.config)
            return 0
        if args.command == "spotify-track":
            from .spotify import playback_state

            playback = playback_state()
            if playback is None:
                raise ValueError("SpotifyのMacアプリで再生中の曲がありません")
            key, position = playback
            print(json.dumps({"track_id": key, "position_s": position}))
            return 0

        from .config import load

        audio, models = load(args.config)
        if args.command == "register-song-range":
            from .song_range import SongRanges, analyze_vocals, note_number, track_id

            key = track_id(args.track)
            if args.range:
                low, high = map(note_number, args.range)
                if low > high:
                    raise ValueError("最低音と最高音の順序を確認してください")
                histogram = dict.fromkeys(range(low, high + 1), 1)
            else:
                histogram = analyze_vocals(args.vocals.expanduser(), models)
            database = SongRanges(models.directory)
            selected = database.register(key, histogram)
            print(json.dumps({"track_id": key, "rvc_shift": selected, "database": str(database.path)},
                             ensure_ascii=False))
            return 0
        if args.command == "register-voice":
            from .voice_models import register

            voice = register(models, args.source.expanduser(), args.index.expanduser() if args.index else None)
            print(json.dumps({"registered_voice": voice.key, "name": voice.name, "rate": voice.rate, "band": voice.band},
                             ensure_ascii=False), flush=True)
            return 0
        if not models.separator:
            raise ValueError("ボーカル・伴奏分離モデルを指定してください")
        if args.command == "doctor":
            import platform
            import shutil
            import mlx.core as mx

            from .pitch_shift import _rubberband
            from .realtime import devices

            try:
                _rubberband()
                rubberband = True
            except RuntimeError:
                rubberband = False
            missing = [str(path) for path in models.required_files() if not path.is_file()]
            ffmpeg = shutil.which("ffmpeg")
            metal = mx.metal.is_available()
            detected = [device["name"] for _, device in devices()]
            print(json.dumps({"macOS": platform.mac_ver()[0], "architecture": platform.machine(),
                              "metal": metal, "ffmpeg": ffmpeg, "rubberband": rubberband,
                              "missing_models": missing,
                              "devices": detected}, ensure_ascii=False, indent=2))
            return int(bool(missing) or not metal or not rubberband)
        if args.command == "live":
            from .realtime import live

            overrides = {key: getattr(args, key) for key in ("input", "output", "sample_rate")
                         if getattr(args, key) is not None}
            live(replace(audio, **overrides), models, args.model, sys.stdin if args.control_stdin else None)
        if args.command == "render":
            from .offline import render

            if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
                parser.error("--seconds は正の有限値を指定してください")
            render(args.source.expanduser(), args.target.expanduser(), audio, models, args.seconds, args.model)
        return 0
    except KeyboardInterrupt:
        print("\n停止しました。", flush=True)
        return 130
    except Exception as error:
        if os.environ.get("ZUNDA_DEBUG") == "1":
            logging.exception("処理を終了しました")
        else:
            print(f"処理を終了しました: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
