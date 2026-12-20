# NightDelay Cam 1.1.0

Galaxy A22 5Gを主な対象にした、完全ローカル型の暗所補正・遅延カメラAndroidアプリです。

## v1.0.0の実装

- Camera2背面カメラ。端末が対応するYUV出力サイズから16:9・720pに近いモードを選択。
- 遅延映像のみ表示。遅延は5〜30秒、1秒単位。
- 遅延バッファ内のタイムライン移動、一時停止、再生、5秒戻し/送り、最新位置への復帰。
- Camera2の自動露出EV補正（初期値+2EVをカメラの対応範囲に丸める）、端末がMANUAL_SENSORを公開する場合の手動ISO・シャッター。手動シャッター上限はセンサーの最大フレーム時間と250msの小さい方。
- 端末が公開する範囲に応じたホワイトバランス（自動・太陽光・曇り・蛍光灯・白熱灯）、夜景シーン（8〜10FPS時）、Camera2高品質ノイズ低減（15FPS以下）。
- 8 / 10 / 15 / 20 / 24 / 30 FPSの目標設定。標準初期値24FPS。暗さ優先なら8〜10FPS、滑らかさ優先なら24〜30FPSを選択。
- LEDライトの手動ON/OFF。カメラ終了時に消灯。
- 毎フレームのY輝度ヒストグラムに応じた適応ガンマ補正。シャドウを持ち上げつつハイライトのクリップを抑える。
- 短い2〜4枚のモーション適応型フレーム合成。サムネイルで位置合わせし、元解像度で合成。画素差の閾値を絞って動体残像を抑制。
- NAFNet-SIDD width32（GPU Delegate）による実画像ノイズ除去と、Zero-DCE（GPU Delegate優先、非対応端末ではCPU fallback）による学習済み低照度補正をローカル実行。AI強度0〜100、既定100%。AI後に適応シャドウカーブとハイライトロールオフを追加。
- AIは専用バックグラウンドスレッドで処理。全フレームは先に軽量ガンマ補正済みで保存し、AI推論が完了したフレームだけ後からAI画像へ置換。AI未処理フレームが暗いまま表示されることを防ぐ。遅い端末ではNAFNet推論頻度を自動的に下げる。
- 遅延再生中のMP4録画。H.264映像、任意のAACマイク音声、MediaStore保存先 Movies/NightDelayCam。
- Original / Enhanced / Both（Originalを左、Enhancedを右に並べた比較動画）。
- アプリ実行中のみカメラ・マイクを使用。バックグラウンドで隠れて撮影しない。通信権限なし。

## AIモデル

- **NAFNet-SIDD-width32**: 実写ノイズの除去向けU-Net。256×256 RGB [0,1] のNCHWテンソルをGPU Delegateで処理します。公開モデルのAndroid実測はPixel 8aで約110ms（従来TFLite GPU Delegate）と報告されています。端末のGPUやドライバーによっては初期化できず、その場合は時間方向合成・カメラISPのノイズ低減へフォールバックします。
- **Zero-DCE**: 暗い画像から画素ごとの照明補正カーブを推定するCNN。512×512 RGB float画像を入力・出力します。GPU Delegateを優先し、GPUが使えない場合はCPU Interpreterへフォールバックします。
- **適応輝度カーブ**: 全フレームのY輝度ヒストグラムに合わせてシャドウを持ち上げ、明るいライト周辺はソフトに圧縮します。
- **時間方向ノイズ低減**: 2〜4枚の短い連写を位置合わせして合成し、動きのある画素は混ぜないようにします。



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

- 24FPSは標準目標であり、端末が実際に出すFPSを保証する値ではありません。暗さ優先の8〜10FPSはシャッターを長くできる反面、動きの速い被写体がカクついたりブレたりします。
- 毎フレームの明るさ補正は軽量なY輝度カーブです。NAFNetとZero-DCEは選択フレームだけを処理するため、AIモデルのGPU対応や熱によってAI画像の更新頻度が変わります。
- NAFNetは62.5MBのFP16モデルでGPUメモリを使用します。Galaxy A22 5G上のGPU Delegate実行はまだ実機測定していません。GPU初期化に失敗した場合はNAFNetを使わず、時間方向ノイズ低減とZero-DCEへ切り替えます。
- 遅延バッファは約100MB上限です。Originalと明るさ補正JPEGを両方保存するため、30秒分は保持できない場合があります。
- Samsung標準カメラのProモードにISO・EV・WBが存在しても、他社アプリから直接呼び出せるとは限りません。手動ISO/シャッターはCamera2のMANUAL_SENSOR対応が公開された端末だけ利用できます。EV/WBも公開された対応範囲に従います。
- CIでのAPKビルド成功はGalaxy A22 5G実機での動作保証ではありません。GPU Delegate、実際のFPS、手動露出、EV補正、WB、LED、熱、長時間録画を実機で確認してください。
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
