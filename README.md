# NightDelay Cam 1.0.0

Galaxy A22 5Gを主な対象にした、完全ローカル型の暗所補正・遅延カメラAndroidアプリです。

## v1.0.0の実装

- Camera2背面カメラ。端末が対応するYUV出力サイズから16:9・720pに近いモードを選択。
- 遅延映像のみ表示。遅延は5〜30秒、1秒単位。
- 遅延バッファ内のタイムライン移動、一時停止、再生、5秒戻し/送り、最新位置への復帰。
- 自動露出と、端末がMANUAL_SENSORに対応する場合の手動ISO・シャッター速度。
- 15 / 20 / 24 / 30 FPSの目標設定。カメラが実際に提供するFPSレンジを確認して設定。
- LEDライトの手動ON/OFF。カメラ終了時に消灯。
- 暗さに応じた4〜12枚のフレーム合成。低解像度サムネイルで位置合わせし、元解像度で合成。変化が大きい画素を混ぜないことで動体残像を抑制。
- アプリ内同梱のZero-DCE TFLiteモデルによるローカル低照度強調。AI強度0〜100。0ではモデル推論を止め、時間方向のノイズ低減と軽いトーン補正を続行。
- AI処理は1本のバックグラウンドスレッドで実行。遅い端末では処理間隔を自動的に広げ、撮影コールバックを止めません。再生はAI処理済みフレームを優先しつつ、未処理フレームでは元の撮影フレームを表示するため、AI推論の待ち時間で映像の動きが停止しません。撮影FPSの初期目標は30FPSです（実際のFPSは端末・露出・負荷に依存）。
- 遅延再生中のMP4録画。H.264映像、任意のAACマイク音声、MediaStore保存先 Movies/NightDelayCam。
- Original / Enhanced / Both（Originalを左、Enhancedを右に並べた比較動画）。
- アプリ実行中のみカメラ・マイクを使用。バックグラウンドで隠れて撮影しない。通信権限なし。

## AIモデル

Zero-DCE (Zero-Reference Deep Curve Estimation) のTFLite変換モデルを使用します。暗い画像から画素ごとの照明補正カーブを推定する軽量CNNです。入力と出力は [1, 512, 512, 3] のRGB float画像です。

モデルカード: https://huggingface.co/mlboydaisuke/zero-dce-litert  
配布ライセンス: Apache-2.0  
固定リビジョン: 607e5d707ecb7d78c406b85721faeab9ba2123ac  
モデルSHA-256: 5df29ea762d9a287c80d83365d55f32b6435738f04de1fef2e17510990ae63d1

モデルはGitHub Actionsで取得し、SHA-256を検証してからAPKへ同梱します。アプリ実行時のダウンロードや外部AI通信はありません。出力は推定補正画像であり、暗闇でセンサーが捉えていない情報を復元するものではありません。

## ビルド

GitHub Actionsが次を実行します。

1. Java 17 / Android SDK 35 / Gradle 8.9を準備。
2. 固定リビジョンのZero-DCEモデルをダウンロードしてSHA-256を検証。
3. testDebugUnitTest と assembleDebug を実行。
4. Debug APKを NightDelayCam-debug-apk Artifactとしてアップロード。

手動ビルドでは、Gradle実行前に同じモデルファイルを app/src/main/assets/zerodce_512.tflite に置いてください。

~~~bash
gradle --no-daemon clean testDebugUnitTest assembleDebug
~~~

出力先: app/build/outputs/apk/debug/app-debug.apk

## 重要な制約

- 720p・30FPS・12枚合成・AI推論を同時に維持できるかは端末温度やカメラ実装に依存します。処理負荷が上がるとAI処理を間引きます。
- 遅延バッファは約100MB上限です。高詳細な映像では30秒ぶん保持できない場合があります。その場合、画面のバッファ時間が遅延時間に達するまで待つ必要があります。
- 手動ISO/シャッターはCamera2のMANUAL_SENSOR対応端末だけ利用できます。非対応ならAUTOのみです。
- Both は左右比較の1本のMP4です。独立したOriginalとEnhancedの2本同時出力ではありません。
- 音声は録画開始後に取得を開始し、最大30秒の遅延映像が追いつくまでAACサンプルを保持して撮影タイムスタンプと同期します。最初の映像フレームが遅延バッファから追いつくまで録画は待機します。
- バックグラウンド録画サービスは実装していません。画面を離れると録画を確定してカメラを停止します。
- CIでのAPKビルド成功はGalaxy A22 5G実機での動作保証ではありません。カメラのFPS、手動露出、LED、長時間録画、熱、音声同期を実機で確認してください。

## 品質監査

20件の不具合・リスク点検と、重大項目5件の修正内容は [AUDIT_V1.0.md](AUDIT_V1.0.md) を参照してください。

## Android要件

- Android 11以降（minSdk 30）
- Camera permission
- マイク録音を使う場合のみRecord Audio permission
- 初回起動後、AIモデルを外部から取得せずに利用
