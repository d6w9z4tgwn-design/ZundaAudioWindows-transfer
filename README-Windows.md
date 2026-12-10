# ZundaAudio Windows 移植版

Windows 11、WSL 2、Ubuntu、NVIDIA GPU用の実験版です。RTX 5050 Laptopでの動作は未検証です。

WindowsにWSL 2、Ubuntu、WSLgとNVIDIAのWSL対応ドライバーを導入してください。WSL上で nvidia-smi が動作することを確認します。WindowsにVB-CABLE等の仮想オーディオデバイスを導入し、Spotifyの出力をその仮想デバイスに設定します。Windowsの既定の録音デバイスをその仮想デバイスの録音側にし、WSLgの入力へ渡します。ヘッドホンはWindowsの既定の出力先に指定します。

プロジェクトをWindowsにコピーし、WSLのUbuntu内でフォルダに移動して ./setup-wsl.sh を実行します。その後 ./start-wsl.sh で起動します。初回セットアップにはインターネットと管理者権限が必要です。Windows側の setup.bat と start.bat からも起動できます。

このパッケージには分離、残響除去、RVC、ContentVec、RMVPE、登録済み音声モデルを含みます。追加のPythonライブラリはセットアップ時に取得します。Spotifyの曲ID取得はmacOS専用のため、WSLでは曲ごとの自動移調に利用されません。

Windowsでの音声ルーティング、CUDA推論、モデル登録・切り替え、再生速度は未検証です。
