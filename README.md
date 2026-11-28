# katago-npu-android

鍦?Android 涓婅窇 KataGo 鐨?NPU 寮曟搸銆備竴涓?`libkatago.so` 鍚屾椂璇?`.tflite`锛圱FLite / QNN锛夊拰 `.dlc`锛圫NPE锛夛紝
缂哄姞閫熸枃浠舵椂鍥炶惤 Eigen CPU銆備互瀛愯繘绋?+ GTP 鐨勬柟寮忚 App 璋冪敤銆?
鍩轰簬 [KataGo](https://github.com/lightvector/KataGo) **v1.18.2**锛圡IT锛夈€傚畬鏁翠笂娓稿巻鍙插凡淇濈暀锛?`upstream` remote 鍙殢鏃跺悎骞讹紱涓婃父鍘熷 README 瀛樹簬 [`docs/upstream/README.md`](docs/upstream/README.md)銆?
## 鐘舵€?
**鐪熸満鍙敤锛屽凡鍙嶈秴鍘熺増銆?* 褰撳墠浠撳簱 = 涓婃父 v1.18.2 瀹屾暣蹇収 + LiteRT/QNN銆丼NPE銆丒igen 涓夊悗绔紝
灏忕背 13 Pro锛圫M8550锛夊疄娴嬶細**寮曟搸 + App 鍐呯疆 20b 鏉冮噸 = 2018/3112 v/s锛屽師鐗?1670**锛堣涓嬨€屾€ц兘銆嶏級銆?
| 闃舵 | 鍐呭 | 鐘舵€?|
| --- | --- | --- |
| 0 | 鐜鍑嗗锛圢DK / CMake / Ninja锛?| 瀹屾垚 |
| 1 | CPU 鐗堬紙Eigen锛変氦鍙夌紪璇?| 瀹屾垚锛坅rm64-v8a锛?|
| 2 | 鍘熺敓 TFLite + QnnTFLiteDelegate锛坕nt8 `.tflite`锛孮NN NPU锛?| 瀹屾垚锛岀湡鏈哄疄娴嬭窇閫氾紙涓嶅啀鐢?LiteRT锛?|
| 3 | SNPE 鍚庣锛坄.dlc`锛孒TP v73锛?| **942 nnEval/s**锛圦NN 鍙傝€?1098锛夛細App 鍘熺敓杩愯鏃?+ 鑷骇 int8 dlc锛堢湡瀹炲眬闈㈡牎鍑嗭級锛? 杈撳嚭榻愬叏銆乺euse 鍋ュ悍銆佽繛璺戦浂宕╂簝 |
| 4 | 鎬ц兘璋冧紭 | 寮曟搸 + 鍐呯疆鏉冮噸鍙嶈秴鍘熺増锛?112 vs 1670 v/s锛夛紱鑷爺閲忓寲 1099 evals/s 涔熷弽瓒呭弬鑰冿紙1070锛夛紝杩囩▼瑙佷笅 |
| 5 | 妯″瀷杞崲娴佹按绾?| 宸茶窇閫氾紙瑙併€屽畼鏂规潈閲?鈫?`.tflite` 鐨勫畬鏁撮摼鏉°€嶏級|

宸插畬鎴愶細宸ュ叿閾炬墦閫氾紙NDK r27c + CMake 4.4.5 + Ninja锛夛紝涓婃父 v1.18.2 鍦?`arm64-v8a` 涓婄紪璇戦€氳繃锛涘師鐢?TFLite + QnnTFLiteDelegate 閫氳矾鍦ㄧ湡鏈哄疄娴嬭窇閫氥€?HYBRID 鏋勫缓锛坄arm64-v8a`锛?32/132 閫氳繃锛屼骇鐗?94.5 MB锛屼笁涓悗绔鍙烽綈鍏紝
`DT_NEEDED` 鍙惈 `libz/libm/libdl/libc`锛圱FLite 涓?SNPE 鍧囪繍琛屾湡 dlopen锛屼笉閾炬帴锛夈€?SNPE 鍚庣绔埌绔凡鍦ㄧ湡鏈洪獙璇侊紙瑙侀樁娈?3 涓庝笅鏂囧悇鑺傦級銆?
### 鏈€缁堣矾绾匡細**int8 + 鐪熷疄灞€闈㈡牎鍑?*锛堟湰鏉′负缁撹锛屽睍寮€瑙佸悗鏂囷級

妯″瀷涓庣簿搴﹀凡缁忓畾妗堬紝涓嶅啀鍒嗗弶锛?
- **绮惧害璧?int8**銆俧p16 鐞嗚涓婃洿鍑嗭紝浣嗗湪杩欏彴鏈哄櫒鐨?HTP 涓婏紝鎴戜滑鑷繁鐨勮浆鎹㈤摼
  鎶婂悓涓€浠界畻瀛愬浘缂栬瘧鍑轰簡 **7.8 鍊嶇殑 DSP 鎸囦护娴?*锛坄in_runlist` 525K vs 鍙傝€?  67K锛岀畻瀛愮洿鏂瑰浘銆佹潈閲嶉€愬瓧鑺備綋绉€佽繍琛屾椂閫夐」鍏ㄩ儴宸插榻愶級锛屽鑷?fp16 鍦?  transformer 涓婂彧鏈?9.6 rows/s 鑰屽弬鑰?dlc 鏈?22锛涜繖涓樊璺濆彧鑳藉湪杞崲鍣?缂栬瘧鍣?  涓€渚цВ鍐筹紝涓嶆槸鍥剧粨鏋勯棶棰樸€?*int8 鐨?20b 璺嚎涓嶅彈姝ゅ奖鍝嶏紝鏄敓浜ф柟妗堛€?*
- **鏍″噯鐢ㄧ湡瀹炴鐩樺眬闈?*锛屼笉鐢ㄥ悎鎴愰殢鏈烘暟銆傚紩鎿庣殑 `KATAGO_DUMP_INPUTS` 鎶婃瘡娆?  鎺ㄧ悊鐪熸鍠傜粰 dlc 鐨勮緭鍏ヨ浆鍌ㄥ嚭鏉ワ紝璺戝嚑鎵嬫灏辫兘鏀堕泦鍑犲崄涓湡瀹炲眬闈細

  | 妯″瀷 | 鎸囨爣 | 鍚堟垚鏍″噯 | **鐪熷疄鏍″噯** |
  | --- | --- | --- | --- |
  | 11b transformer | policy KL | 0.4541 | **0.0468**锛?.7脳鈫擄級 |
  | 11b transformer | Score/Value 鐩稿璇樊 | ~0.27 / ~0.21 | **~0.16 / ~0.13** |
  | **20b锛堢敓浜э級** | policy KL | 0.0946 | **0.0778** |
  | **20b锛堢敓浜э級** | **top-1 閫夌偣涓€鑷寸巼** | 9/12 | **11/12锛?5%鈫?2%锛?* |

  閫熷害涓嶅彈褰卞搷锛?0b 鐪熷疄鏍″噯鐗?**942 nnEval/s**锛堝悎鎴愮増 912-915锛屽樊寮傚湪鍣０鍐咃級銆?- 瀹屾暣鍙鐜版祦绋嬶紙涓変釜鑴氭湰閮藉凡鍏ュ簱锛夛細

  ```bash
  # 1) 鏀堕泦鐪熷疄灞€闈細璺戝嚑鎵嬫锛屽紩鎿庢妸鍠傜粰妯″瀷鐨勮緭鍏ュ師鏍疯浆鍌?  KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model 20b.bin.gz -config gtp.cfg
  adb pull /data/local/tmp/cal ./cal

  # 2) 鍒囧垎鏍″噯/鐣欏嚭娴嬭瘯锛屽悓鏃朵骇鍑?dlc 涓?tflite 涓ょ鏍煎紡鐨勬牎鍑嗘暟鎹?  python scripts/make_calibration.py --dump ./cal --out ./calib \
      --holdout 12 --order mask,spatial,global     # 椤哄簭浠?qairt-dlc-info 涓哄噯

  # 3) 閲忓寲锛堢湡瀹炴牎鍑嗭級
  python scripts/quantize_dlc.py --dlc float.dlc --out int8.dlc \
      --input-list ./calib/input_list.txt
  python scripts/quantize_tflite.py float.tflite int8.tflite --rep-dir ./calib
  ```

  `--holdout` 浼氭妸鏈€鍚?N 涓牱鏈帓闄ゅ湪鏍″噯闆嗕箣澶栧苟鍦?`split.json` 閲屾爣鍑猴紝
  鐢ㄦ潵娴?閲忓寲鍣ㄦ病瑙佽繃"鐨勫眬闈㈢殑璇樊銆?*鏍″噯闆嗕笌娴嬭瘯闆嗙粷涓嶈兘娣风敤**鈥斺€旀贩鐢ㄤ細璁?  鐪熷疄鏍″噯鐪嬭捣鏉ユ瘮鍚堟垚鏍″噯鏇村樊锛堝疄娴嬭繃涓€娆★細policy KL 0.36鈫?.36锛夛紝绾补鏄?  娴嬭瘯杈撳叆鍑轰簡鏍″噯鍒嗗竷銆?
### 閲忓寲妯″瀷鐨勪笁涓€傜敤杈圭晫锛堥兘瀹炴祴杩囷紝涓嶆槸鐚滅殑锛?
鍥哄畾褰㈢姸 + 瀹氳寖鍥撮噺鍖栧繀鐒朵細甯︽潵涓€浜?杩欐潯妯″瀷鍙湪杩欎釜鑼冨洿閲屾湁鏁?鐨勯檺鍒躲€備笁涓?杈圭晫銆佹垚鍥犲拰缁撹濡備笅銆?
**1. 灏忔鐩橈細涓嶆槸閲忓寲鐨勯攨锛岀己涓€涓厤缃」**

`.dlc` / `.tflite` 鏄?*鍥哄畾 19脳19 鐨勫浘**锛堣緭鍏?`[1,22,19,19]`锛屽唴閮?reshape 鍏ㄦ槸
361锛夈€傝€?GTP 榛樿 `nnXLen = boardXSize`锛屾墍浠?`boardsize 13` 鏃跺紩鎿庢寜 13脳13=169
鍑嗗杈撳叆锛屾挒涓婂浘瑕佹眰鐨?361锛?
```
Neural net: SNPE input 'InputMask' expects 361 elements, engine has 169
```

**淇硶鏄笂娓歌嚜甯︾殑 config 椤癸紝涓嶇敤鏀逛唬鐮併€佷笉鐢ㄩ噸鏂板鍑?*锛?
```ini
gtpForceMaxNNSize = true    # nnXLen/nnYLen 鍥哄畾涓?Board::MAX_LEN锛屽皬妫嬬洏 padding 鍒?19脳19
```

瀹炴祴锛氬姞涓婂悗 13脳13 姝ｅ父钀藉瓙锛圕13 / B13锛夛紱`requireExactNNLen` 鍚屾椂琚疆 false锛?鍗冲厑璁?妫嬬洏姣斿浘灏?銆侹ataGo 鐢?spatial 鐨?mask锛堟鐩樺鐨勭偣缃?0锛夎〃杈炬鐩樺ぇ灏忥紝
鍏ㄥ眬鐗瑰緛閲?*娌℃湁**妫嬬洏灏哄瀛楁锛屾墍浠?19脳19 鐨勫浘鏈嶅姟灏忔鐩樻槸璁捐鍐呰涓恒€?
**2. 瓒呭ぇ妫嬬洏锛氬綋鍓嶆瀯寤烘槸缂栬瘧鏈熶笂闄?19**

`cpp/game/board.h` 鐨?`COMPILE_MAX_BOARD_LEN` 榛樿 19锛宍Board::MAX_LEN` 鍙栧畠锛?`NNPos::MAX_BOARD_LEN` 鍜?`MAX_NN_POLICY_SIZE`锛? 闈㈢Н+1锛夐兘浠庡畠娲剧敓鈥斺€?*鍏ㄩ儴鏄?缂栬瘧鏈熷父閲忥紝杩愯鏃舵敼涓嶄簡**銆傛垜浠殑 `build-android.sh` 娌℃湁瑕嗙洊锛屾墍浠ワ細

```
? unacceptable size (Board::MAX_LEN is 19, consider increasing and recompiling)
```

涓婃父涓烘鎻愪緵浜嗕袱涓。锛坄cpp/CMakeLists.txt`锛夛細

| 閫夐」 | 涓婇檺 | 瀹樻柟澶囨敞 |
| --- | --- | --- |
| 榛樿 | 19 | 鈥?|
| `-DUSE_BIGGER_BOARDS_EXPENSIVE=1` | **50** | *"will use more memory and slow down KataGo, even when playing on boards of size 19"* |
| `-DCOMPILE_MAX_BOARD_LEN=N` | N | 鎵嬪啓鍊硷紝`Board::MAX_LEN` 鐩存帴鐢?|

**鎵€浠?鏀寔 50 璺?鐨勪唬浠锋槸 19 璺篃涓€璧峰彉鎱€佸唴瀛樺彉澶?*鈥斺€旇繖姝ｆ槸瀹冨悕瀛楅噷
`EXPENSIVE` 鐨勬剰鎬濄€傚疄璺典笂搴旇**缂栬瘧涓や唤寮曟搸**锛?9 璺爣鍑嗙増 + 50 璺ぇ妫嬬洏鐗堬級锛?鎸夊満鏅€夛紝鑰屼笉鏄彧鍑轰竴浠?50 璺増銆?
鑰屼笖寮曟搸鏀寔 鈮?鑳界敤锛氬ぇ妫嬬洏杩橀渶瑕?*瀵瑰簲灏哄鐨勫姞閫熷浘**锛?9脳19 鐨勫浐瀹?dlc 瑁呬笉涓?25脳25 鐨?buffer锛夛紝浠ュ強**閽堝澶ф鐩樿缁冪殑妯″瀷**锛堝畼鏂硅鏄庯細瀹樻柟缃戠粶鏈负澶ф鐩?璁粌锛宍should work fine for mildly larger sizes (21,23,25)`锛夈€?
**妫嬬洏灏哄瀹炴祴鐭╅樀**锛堥儴缃茬殑鍥哄畾 19脳19 int8 鍥?+ `20b`锛夛細

| boardsize | 鏃?`gtpForceMaxNNSize` | 鍔犺閰嶇疆 |
| --- | --- | --- |
| 9 | 鉁?`expects 361, engine has 81` | 鉁?姝ｅ父钀藉瓙 |
| 13 | 鉁?`expects 361, engine has 169` | 鉁?|
| 17 | 鉁?`expects 361, engine has 289` | 鉁?|
| 19 | 鉁?| 鉁?|
| **20 / 21** | 鉁?`unacceptable size (MAX_LEN is 19)` | 鉁?鍚屾牱鎷掔粷锛堢紪璇戞湡锛墊

鍗筹細**浠绘剰 鈮?9脳19 鍏辩敤涓€涓ā鍨?*锛坧adding 杩?19脳19锛夛紝>19 鎵嶉渶瑕侀噸缂栧紩鎿?閲嶅鍥俱€?
**3. 澶?komi锛氫細琚?int8 杈撳叆閲忓寲鎴柇锛屽凡淇?*

komi 鏄?*褰掍竴鍖栬緭鍏?*鑰屼笉鏄潈閲嶏細`rowGlobal[5] = selfKomi/20`
锛坄fillRowV7`锛寁ersion 40017 璧风敤 /20锛涙洿鏃╃殑 V3-V5 鐢?/15锛夛紝骞朵笖
`selfKomi` 鍏堣 clamp 鍒?`卤(妫嬬洏闈㈢Н+1)`銆?
鎵€浠?int8 鐨?InputGlobal 閲忓寲鍖洪棿灏辨槸 **komi 鐨勫彲鐢ㄨ寖鍥?*銆傚疄娴?dump 寮曟搸鍙戝嚭鐨?鐪熷疄杈撳叆鍊硷紝涓庨儴缃?dlc 鐨勭紪鐮佸尯闂村姣旓細

| komi | 寮曟搸鍙戝嚭鐨?`rowGlobal[5]` | 缃戠粶瀹為檯鏀跺埌锛堢湡瀹炴牎鍑?卤0.5锛?|
| --- | --- | --- |
| 7.5 | 0.3750 | 0.3750锛坘omi 7.50锛夆湏 |
| 9.5 | 0.4750 | 0.4750锛坘omi 9.50锛夆湏 |
| **20** | 1.0000 | **0.4976锛坘omi 9.95锛夆湕 楗卞拰** |
| **200** | 鈭?0.0000 | **鈭?.5015锛坘omi 鈭?0.03锛夆湕 楗卞拰** |

鍗筹細鐢ㄧ湡瀹炲眬闈㈡牎鍑嗗嚭鏉ョ殑 int8 妯″瀷**鍙 komi 卤10 浠ュ唴鐨勫灞€鍙俊**銆?
**淇硶锛坄make_calibration.py --global-fill 20`锛?*锛氬線鏍″噯闆嗛噷杩藉姞涓よ"鐪熷疄鐗瑰緛
+ 鏋佺 komi"鐨勬牱鏈紝鎶婅緭鍏ュ尯闂存拺鍒扮洰鏍囪寖鍥淬€備袱涓繀椤绘敞鎰忕殑鐐癸細

- **閲忓寲鍣ㄤ笉鑳藉姞 `--use_enhanced_quantizer`**銆傚畠浼?浼樺寲"鍖洪棿骞舵妸杩欎簺绂荤兢鐐瑰綋
  鍣０瑁佹帀鈥斺€斿疄娴嬪姞浜?enhanced 鍚庯紝鏋佸€兼牱鏈彧褰卞搷浜嗗唴閮ㄥ紶閲忥紙`卤4.44`锛夛紝杈撳叆
  缂栫爜浠嶆槸 `卤0.5`锛涙崲鎴?regular 閲忓寲锛堜弗鏍煎彇 min/max锛夊悗绔嬪嵆鍙樻垚
  `-1.0039..0.9961`锛坘omi 卤20锛夈€?- 鑼冨洿涓嶆槸瓒婂瓒婂ソ锛歚--global-fill 20` 鈫?komi 卤20銆乲omi 绮惧害 0.156锛?  鑻ユ寜涓婃父 clamp 涓婇檺濉?362锛屽尯闂村彉鎴?卤18.1銆乲omi 绮惧害閫€鍖栧埌 2.84銆傞粯璁?20 澶熺敤銆?
淇鍚庡疄娴?**944 nnEval/s**锛堝師 942锛屾棤閫€鍖栵級銆佽惤瀛愭甯搞€?
**椤哄甫璇存槑 spatial 渚?*锛欼nputSpatial/InputMask 鐨勯噺鍖栧尯闂存槸 `0..1`锛堢壒寰佹湰韬?灏卞綊涓€鍒拌繖涓寖鍥达級锛屼笉鍙楁鐩樺ぇ灏忔垨 komi 褰卞搷锛涘皬妫嬬洏鐨勫樊寮傚彧浣撶幇鍦?mask 鐨?0
鏇村锛屼粛鍦ㄥ尯闂村唴銆?
**komi 鑼冨洿 鈫?绮惧害鏄釜瀹氶噺鏉冭　**锛? bit 绾挎€ч噺鍖栵紝255 绾э紝`rowGlobal[5] = komi/20`锛夛細

| 瑕嗙洊鑼冨洿 | InputGlobal 鍖洪棿 | 涓€绾т唬琛?| komi 鍒嗚鲸鐜?| komi=7.5 浼氳閲忓寲鎴?|
| --- | --- | --- | --- | --- |
| komi 卤10 | 卤0.5 | 0.0039 | 0.078 鐩?| 鈮?.50 |
| **komi 卤20锛堝綋鍓嶉儴缃诧級** | 卤1.0 | 0.0078 | **0.156 鐩?* | 鈮?.50 |
| komi 卤50 | 卤2.5 | 0.0196 | 0.39 鐩?| 鈮?.45 |
| komi 卤200 | 卤10.0 | 0.0784 | **1.57 鐩?* | **鈮?.84锛堣宸?0.34 鐩級** |
| komi 卤362锛堝紩鎿?clamp 涓婇檺锛墊 卤18.1 | 0.142 | 2.84 鐩?| 鈮?.8~8.5 |

**缁撹锛氳鐩栨瀬绔?komi 浼氳繛甯︾壓鐗插父瑙?komi 鐨勭簿搴?*鈥斺€斿洜涓洪噺鍖栧尯闂存槸鏁存潯鏇茬嚎鍏辩敤鐨勶紝
鎾戝埌 卤200 鏃?komi=7.5 浼氭湁绾?0.34 鐩殑閲忓寲璇樊銆傛墍浠ャ€屼竴浠芥潈閲嶉€氬悆銆嶄笉鏄ソ鏂规锛?搴旇鎸夌敤閫斿垎锛?
- **甯歌瀵瑰眬鏉冮噸**锛歚--global-fill 20`锛坘omi 鍒嗚鲸鐜?0.156 鐩紝鍑犱箮鏃犳崯锛夛紱
- **鏋佺 komi 鏉冮噸**锛歚--global-fill 200`锛堝垎杈ㄧ巼 1.57 鐩級鈥斺€斾絾鏋佺 komi 涓嬭儨璐?  鏃╁凡鎮畩锛?.57 鐩殑鍒嗚鲸鐜囧鍐崇瓥褰卞搷鍙互蹇界暐锛?- 鑻ヤ袱浠介兘瀚岄夯鐑︿笖鏋佺鍦烘櫙瑕佹眰楂樼簿搴︼紝璇ュ満鏅洿鎺ョ敤**闈為噺鍖?*妯″瀷锛坒p16/float32
  鎴?Eigen锛夛紝int8 鏈潵灏辨槸鎷跨簿搴︽崲閫熷害銆?
#### 銆屼竴浠?卤200 鐨勬潈閲嶆棩甯镐笅 7.5 璐寸洰銆嶅疄娴嬶細浼氭槑鏄惧彉寮憋紝浣?*涓嶆槸鍥犱负 komi**杩欎釜缁勫悎鍊煎緱鍗曠嫭娴嬶紝鍥犱负鐩磋涓?komi 鍙槸宸?0.34 鐩?搴旇鏃犲叧绱ц锛屽疄娴嬪嵈涓嶆槸锛?
鍚屼竴鎵?12 涓暀鍑虹湡瀹炲眬闈紙komi 鍏ㄦ槸 卤7.5锛夛紝涓変釜 dlc 瀵规瘮锛坧olicy 寮犻噺锛夛細

| 鏉冮噸 | policy KL | max\|螖\| | **top-1 閫夌偣涓€鑷?* |
| --- | --- | --- | --- |
| float32锛堝熀鍑嗭級 | 鈥?| 鈥?| 鈥?|
| **int8锛屾牎鍑?卤20** | 0.0926 | 1.60 | **10/12锛?3%锛?* |
| **int8锛屾牎鍑?卤200** | 0.2975 | 3.24 | **7/12锛?8%锛?* |

鍙樺樊寰堟樉钁椼€備絾闅旂瀹為獙璇佹槑**鏍瑰洜涓嶆槸 komi 鐨勯噺鍖栬宸?*锛氭嬁 float32 妯″瀷璺戝悓涓€鎵?灞€闈紝鍙妸 komi 杈撳叆浠?7.50 鏀规垚 7.84锛埪?00 缂栫爜涓?7.5 浼氳閲忓寲鎴愮殑鍊硷紝璇樊
0.34 鐩級锛岃緭鍑哄嚑涔庝笉鍙樷€斺€?*policy KL=0.00028銆乼op-1 涓€鑷?12/12**銆?
鐪熸鐨勫師鍥犳槸**鏋佸€兼牎鍑嗘牱鏈薄鏌撲簡鍐呴儴婵€娲荤殑閲忓寲鑼冨洿**銆備负浜嗚 rowGlobal[5] 瑕嗙洊
卤10锛屾牎鍑嗛泦閲岄偅涓よ"komi=卤200"鐨勬牱鏈細鎶婄綉缁?*涓嬫父**婵€娲诲€兼拺澶т竴涓噺绾?锛坄k200` vs `k20` 鐨勭紪鐮佽法搴︽瘮锛夛細

| 寮犻噺 | 卤20 鏉冮噸璺ㄥ害 | 卤200 鏉冮噸璺ㄥ害 | 姣斿€?|
| --- | --- | --- | --- |
| `rconv1/pre/mask` / `rconv1/actv1` | 3.117 | **40.758** | **13.1脳** |
| `rconv2/actv1` | 3.463 | 34.693 | 10.0脳 |
| `sv3/b/324` | 2.864 | 23.238 | 8.1脳 |
| `valuehead/v/gpsum` | 2225.8 | 15449.3 | 6.9脳 |

璺ㄥ害娑?7-13 鍊?= 閭ｄ簺寮犻噺鐨勯噺鍖栧垎杈ㄧ巼鎺?7-13 鍊嶏紝鏁翠釜缃戠粶绮惧害璺熺潃鎺夈€?
**鎵€浠ャ€屼竴浠芥潈閲嶉€氬悆銆嶅湪 int8 涓婂仛涓嶅埌鏃犳崯**锛屼袱涓彲琛屾柟鍚戯細

1. **鍒嗕袱浠芥潈閲?*锛堟帹鑽愶級锛氬父瑙?卤20銆佹瀬绔?卤200锛屾寜 komi 鍒囨崲銆備袱浠介兘 22.6MB锛?   鍒囨崲鎴愭湰寰堜綆銆?2. **鍙墿杈撳叆銆佷笉鎵╁唴閮?*锛氶渶瑕佽閲忓寲鍣ㄥ杈撳叆鐢ㄦ寚瀹氱紪鐮併€佸唴閮ㄤ粛鑷姩浼樺寲銆俙snpe-dlc-quant`
   鍋氫笉鍒帮紙`regular` 涓ユ牸鍙?min/max 浼氳鏋佸€兼薄鏌擄紝`enhanced` 鍙堜細鎶婃瀬鍊煎綋鍣０瑁佹帀锛?   瀹炴祴鏋佸€煎彧鍓╁唴閮ㄥ紶閲忕殑褰卞搷鑰岃緭鍏ヤ粛鍋滃湪 卤0.5锛夛紱瀹樻柟璺緞鏄?   `qairt-converter --quantization_overrides` 鍦?*杞崲闃舵**鍐欏叆杈撳叆缂栫爜锛屽啀閰?   `snpe-dlc-quant --override_params` 淇濈暀锛岄渶瑕佷粠 ONNX 閲嶈浆涓€閬嶃€?
锛坘omi 鍒嗚鲸鐜?1.57 鐩椂锛屽父瑙?komi 鐨?0.34 鐩宸富瑕佸奖鍝?*褰㈠娍鍒ゆ柇鐨勭粷瀵瑰€?*锛?瀵?*鐫€娉曢€夋嫨**褰卞搷杈冨皬鈥斺€旀悳绱細鐢ㄨ儨鐜囧弽棣堥儴鍒嗘姷娑堬紝浣嗕笉濡備笓鐢ㄦ潈閲嶅共鍑€銆傦級

#### 閭ｃ€屽彧鎸?7.5 鏍″噯銆嶄細涓嶄細鏇村噯锛熲€斺€?鍘嬩笉涓嬪幓锛岃€屼笖**鏈寸礌鐪熷疄鏍″噯灏辨槸鏈€浼?*

涓€涓嚜鐒剁殑鎯虫硶鏄?鎴戞棩甯稿氨涓?7.5锛屾妸绐楀彛鏀跺埌 卤7.5 搴旇鏇村噯"銆?*鍋氫笉鍒帮紝鑰屼笖涓嶉渶瑕?*锛?
InputGlobal 鏄?**19 缁村叡鐢ㄤ竴涓噺鍖栧弬鏁?*锛岃€屽喅瀹氱獥鍙ｅ搴︾殑涓嶆槸 komi 閭ｄ竴缁达紝鏄?**绱㈠紩 18 鐨?komi parity wave**锛坄fillRowV7` 閲?`rowGlobal[18] = wave`锛夈€傚疄娴?62 涓?鐪熷疄灞€闈㈤€愮淮缁熻锛?
| 缁村害 | 鐗瑰緛 | min | max |
| --- | --- | --- | --- |
| 5 | komi/20 | -0.375 | 0.375 |
| **18** | **komi parity wave** | **-0.500** | **0.500** |
| 鍏朵綑 17 缁?| pass/瑙勫垯/encore 绛夋爣蹇?| 0 | 0 |

wave 鏄?komi 濂囧伓鎬х殑涓夎娉紝komi=7.5锛堝妫嬬洏涓嶅彲鍜岋級姝ｅソ鍙栧埌 卤0.5銆傛墍浠ワ細

- `--global-fill 7.5` 瀹炴祴浜у嚭鐨勭獥鍙?*浠嶆槸 卤0.5**锛堣 wave 椤朵綇锛宖ill 鍊兼瘮瀹冨皬锛屾棤鏁堬級锛?- 寮鸿鍘嬪埌 卤0.375 浼?*鎴柇 wave**鈥斺€?2/62 涓湡瀹炴牱鏈殑鍏冪礌 18 鍏ㄩ儴琚?clip銆?
涓変釜绐楀彛鍦?komi 卤7.5 鐪熷疄灞€闈笂鐨勫疄娴嬶紙12 涓暀鍑烘牱鏈紝policy锛夛細

| InputGlobal 绐楀彛 | komi 瑕嗙洊 | komi 鍒嗚鲸鐜?| policy KL | top-1 涓€鑷?|
| --- | --- | --- | --- | --- |
| **卤0.5锛堟湸绱犵湡瀹炴牎鍑嗭紝涓嶅姞 `--global-fill`锛?* | **卤10** | **0.078 鐩?* | **0.0778** | **11/12** |
| 卤1.0锛坄--global-fill 20`锛墊 卤20 | 0.157 鐩?| 0.0926 | 10/12 |
| 卤10锛坄--global-fill 200`锛墊 卤200 | 1.57 鐩?| 0.2975 | 7/12 |

**缁撹锛氫笉鍔?`--global-fill` 鐨勬湸绱犵湡瀹炴牎鍑嗗氨宸茬粡鏄簿搴︽渶浼樼殑鏃ュ父閰嶇疆**锛堢獥鍙ｈ
wave 鑷劧瀹氬湪 卤0.5 = komi 卤10锛屽垎杈ㄧ巼 0.078 鐩級锛涘姞 fill 鍙槸鐢ㄧ簿搴︽崲 komi 鑼冨洿銆?鎵€浠ユ潈閲嶇殑姝ｇ‘鍒嗗眰鏄細

| 鐢ㄩ€?| 鍋氭硶 | komi 瑕嗙洊 | 鍒嗚鲸鐜?|
| --- | --- | --- | --- |
| **鏃ュ父锛堟帹鑽愰粯璁わ級** | 鐪熷疄鏍″噯锛?*涓嶅姞** `--global-fill` | 卤10 | 0.078 鐩?|
| 闇€瑕佺◢澶?komi | `--global-fill 20` | 卤20 | 0.157 鐩?|
| 鏋佺 komi | `--global-fill 200` | 卤200 | 1.57 鐩紙涓斿唴閮ㄦ縺娲昏鎾戝ぇ锛岃涓婏級|

鏃ュ父杩欎唤**涓嶉渶瑕侀澶栧姩浣?*锛屽氨鏄?`scripts/quantize_dlc.py --input-list <鐪熷疄鏍″噯>` 鐨?杈撳嚭锛涙垜浠鍓嶉儴缃茬殑 `20b_int8_k20`锛埪?0锛夊弽鑰屾槸娆′紭鐨勶紝鏃ュ父鍦烘櫙搴旀崲鍥炴湸绱犵湡瀹炴牎鍑嗙増銆?
#### 娣峰悎绮惧害鑳藉悓鏃惰В鍐炽€屾瀬绔?komi銆嶅拰銆岀簿搴︺€嶁€斺€斾唬浠锋槸閫熷害

鍓嶉潰璇?涓€浠芥潈閲嶉€氬悆鍋氫笉鍒版棤鎹?锛岄偅鏄寚**绾?int8**銆傛崲鎴?*娣峰悎绮惧害**灏辨病鏈夎繖涓煕鐩句簡锛?`snpe-dlc-quant` 鏈韩鏀寔 8/16 浣嶏紙`--act_bitwidth` / `--weights_bitwidth`锛夛紝瀹炴祴

```bash
snpe-dlc-quant --input_dlc 20b_full.dlc --output_dlc 20b_act16.dlc \
    --input_list <鍚?komi卤200 鏋佸€艰鐨勬牎鍑? --act_bitwidth 16
```

浜у嚭 **鏉冮噸 int8 + 婵€娲?uFxp_16**锛宒lc 浠嶆槸 22.6MB锛堟潈閲嶆病鍙樺ぇ锛夛紝鑰?InputGlobal 鍙樻垚锛?
```
InputGlobal  uFxp_16  min -10.0002  max 9.9998  scale 0.000305
                     -> komi 卤200锛屽垎杈ㄧ巼 0.0061 鐩?```

**涓€濂楁潈閲嶅悓鏃舵嬁鍒?卤200 鐨勮寖鍥村拰 0.006 鐩殑鍒嗚鲸鐜?* 鈥斺€?姣旂函 int8 瑕嗙洊 卤200 鏃剁殑
1.57 鐩ソ **257 鍊?*锛岀敋鑷虫瘮绾?int8 瑕嗙洊 卤10 鏃剁殑 0.078 鐩繕濂?13 鍊嶃€?
绮惧害瀹炴祴锛?2 涓暀鍑虹湡瀹炲眬闈紝policy锛宖loat32 涓哄熀鍑嗭級锛?
| 鏉冮噸 | policy KL | top-1 涓€鑷?|
| --- | --- | --- |
| 绾?int8锛屄?0 | 0.0778 | 11/12 |
| 绾?int8锛屄?00 | 0.2975 | 7/12 |
| **娣峰悎锛氭潈閲?int8 + 婵€娲?uFxp_16锛埪?00锛?* | **0.0437** | 10/12 |

娣峰悎绮惧害涓嶄粎瑙ｅ喅浜?komi 鑼冨洿锛?*鏁翠綋绮惧害杩樻瘮绾?int8 鏇村ソ**锛圞L 0.0437 鏈€浣庯級銆?
**浠ｄ环鏄€熷害**锛氬悓涓€ 20b 鏉冮噸锛?*520 nnEval/s**锛堢函 int8 鏄?944锛夛紝鍗?**-45%**銆?6 浣嶆縺娲?鍦?HTP 涓婂氨鏄洿璐点€傛墍浠ュ悎鐞嗙殑鐢ㄦ硶鏄寜鍦烘櫙閫夛細

| 鍦烘櫙 | 鏉冮噸 | 閫熷害 | komi |
| --- | --- | --- | --- |
| 鏃ュ父瀵瑰眬 | 绾?int8锛屾湸绱犵湡瀹炴牎鍑?| 944 | 卤10 |
| **闇€瑕佹瀬绔?komi锛屽彲鎺ュ彈杈冩參** | **娣峰悎 act16** | 520 | **卤200 @0.006 鐩?* |
| 鏋佺 komi 涓旇蹇?| 绾?int8 + `--global-fill 200` | 944 | 卤200 @1.57 鐩?|

**寮曟搸渚у凡鏀寔**锛坄cpp/neuralnet/snpebackend.cpp`锛夛細`uFxp_16` 鐨勭紪鐮佺被鍨嬫槸 TF16锛坱ype=11锛夛紝
鍜?fp16 涓€鏍锋槸 `elemSize==2`锛岄潬 **`step>0` 鍖哄垎**鈥斺€擿step>0` 鏄?16 浣嶅畾鐐癸紙`TfN(stepFor0,
step, 16)`锛岀爜绌洪棿 0..65535锛夛紝`step==0` 鎵嶆槸 fp16锛坄FloatN(16)`锛夈€傚疄娴?`stepFor0`
鎺ㄥ姝ｇ‘锛圛nputGlobal 寰?32768銆乷utput 寰?61901/65535锛夛紝5 杈撳嚭缁戝畾姝ｅ父銆佽惤瀛愬悎鐞?锛堢涓€鎵?C19 涓?float32 涓€鑷达級銆?
**鍙互鐩存帴瑕嗙洊 卤362**锛堝紩鎿庤嚜韬殑 komi clamp 涓婇檺 = 妫嬬洏闈㈢Н+1锛夛細鐢?`--global-fill 362` + `--act_bitwidth 16`锛屽緱鍒?
```
InputGlobal  uFxp_16  komi 卤362, resolution 0.011 鐩?瀹炴祴 policy KL=0.0433, top-1 10/12   锛堜笌 卤200 鐨?0.0437 鎸佸钩锛?```

涔熷氨鏄 **16 浣嶅畾鐐逛竴娆″氨鑳借鐩栧紩鎿庡厑璁哥殑鍏ㄩ儴 komi 鑼冨洿锛屼笖绮惧害鍑犱箮涓嶆崯澶?*
锛?.011 鐩?vs 鍙鐩?卤20 鏃剁函 int8 鐨?0.156 鐩繕濂?14 鍊嶏級銆傞€熷害浠嶆槸 520 nnEval/s銆?
#### 20b 涓?tflite/QNN 鍏跺疄鏇村揩鈥斺€斾絾瀹冪殑 komi 閲忓寲鑼冨洿鏈夊潙

鍚屾牱 20b锛屼袱鏉″悗绔殑鍘嗗彶瀹炴祴鏄?**tflite/QNN 1098 nnEval/s > SNPE 944**锛屾墍浠?`tflite` 鎵嶆槸 20b 鐨勪富鍔涜矾寰勩€備絾妫€鏌ラ噺鍖栧弬鏁版椂鍙戠幇鐜版湁 tflite 妯″瀷鐨?`InputGlobal` 鏄?**per-tensor** 鍗?scale锛岃寖鍥村彧鏈夛細

| 妯″瀷 | InputGlobal 閲忓寲鑼冨洿 | 绛夋晥 komi |
| --- | --- | --- |
| `20b_int8.tflite`锛?098 閭ｄ釜锛墊 0.0 .. 2.00 | **0 .. +40锛岃礋 komi 鍏ㄨ鎴柇** |
| `pool_int8_asym.tflite` | -0.029 .. 1.79 | -0.6 .. +36 |

komi 鏄?`selfKomi/20` 鑰?`selfKomi` 鏄?*褰撳墠琛屾鏂硅瑙?*锛岀櫧鏂逛负璐熲€斺€旀墍浠ョ幇鏈?tflite 妯″瀷鍦ㄧ櫧鏂硅瘎浼版椂鎶?komi 涓€寰嬫埅鎴?0锛岀瓑浠蜂簬绯荤粺鎬у亸宸崐涓?komi銆傝繖鏄?閫熷害娴嬭瘯鐪嬩笉鍑烘潵鐨勶紙`nnEval/s` 涓庡畠鏃犲叧锛夛紝蹇呴』鏌ラ噺鍖栧弬鏁版墠浼氭毚闇层€?
宸茶瘯杩囩敤鐪熷疄鏍″噯锛坄--rep-dir` 鎸囧悜鍚?komi卤362 鏋佸€艰鐨?npy锛夐噸鏂伴噺鍖?20b tflite锛?缁撴灉鑼冨洿浠嶆槸 0..2.2 鈥斺€?鍜?SNPE 渚х殑 `--use_enhanced_quantizer` 鍚屾牱鐨勬瘺鐥咃細
**閲忓寲鍣ㄦ妸鏋佸€煎綋绂荤兢鍊艰鎺変簡**銆傛墍浠?tflite 璺緞瑕佹嬁鍒板 komi 鑼冨洿锛岄渶瑕?锛坅锛夊叧鎺?缁曞紑閭ｅ鑼冨洿浼樺寲锛屾垨锛坆锛夋敼鐢?TFLite 鐨?**16x8 閲忓寲**锛?6 浣嶆縺娲?+
8 浣嶆潈閲嶏紝瀹樻柟鏀寔鐨勬贩鍚堢簿搴︽柟妗堬級銆傝繖涓ゆ潯閮借繕娌￠獙璇侊紝鏄?tflite 渚х殑寰呭姙銆?
#### 鍏抽敭锛欰pp 鑷繁鐨?20b.tflite 鐢ㄧ殑鏄€宖loat32 I/O + int8 鍐呴儴銆?
娌跨潃 komi 鑼冨洿闂鍘绘煡 App 鑷甫鐨勬ā鍨嬶紝鍙戠幇瀹冩牴鏈笉鏄?int8 I/O锛?
```
D:\DS\go\20b.tflite锛圓pp 鍐呯疆锛?5.4MB锛?  tensor dtypes: INT8脳245, INT32脳57, FLOAT32脳5
  inputs : swa_model/BiasAdd, swa_model/Reshape_3,
           swa_model/mask_sum_hw_sqrt, swa_model/inv_mask_sum_hw   鈫?鍏ㄦ槸 FLOAT32
  output : swa_model/add_93                                        鈫?FLOAT32
```

**float32 杩涖€乫loat32 鍑恒€佷腑闂?int8** 鈥斺€?杩欐槸 TFLite 鏍囧噯鐨勩€屽叏鏁存暟閲忓寲 + float I/O銆嶃€?瀵圭収鎴戜滑鑷骇鐨勬ā鍨嬶紙`pool_int8_asym` 杈撳叆鏄?`INT8`锛夊拰鍙傝€?dlc锛?961 涓紶閲忓叏
`Float_16`銆侀浂閲忓寲缂栫爜锛屽嵆绾?fp16锛夛細

| 妯″瀷 | I/O 绮惧害 | 鍐呴儴 | komi 鑼冨洿 |
| --- | --- | --- | --- |
| App 鍐呯疆 `20b.tflite` | **float32** | int8 | **涓嶅彈闄?*锛堟牴鏈病閲忓寲 I/O锛墊
| 鎴戜滑鑷骇 tflite | int8 | int8 | 卤40 涓旇礋鍊艰鎴柇 |
| 鍙傝€?`kata1-tf3-*.dlc` | Float_16 | Float_16锛堢函 fp16锛墊 涓嶅彈闄?|

**鎵€浠?komi 琚檺鍒朵綇鏄垜浠嚜宸遍€夌殑 int8-I/O 閫犳垚鐨勶紝涓嶆槸閲忓寲鐨勫繀鐒躲€?*
姝ｇ‘鍋氭硶鏄収 App 鐨勬牱瀛愬仛 **float32 I/O + int8 鍐呴儴**锛?
- komi **瀹屽叏涓嶅彈闄?*锛堜笉鐢?`--global-fill`锛屼篃涓嶇敤 16 浣嶅畾鐐癸級
- 鍙湪鍥剧殑鍏ュ彛/鍑哄彛鍚勫仛涓€娆?float鈫攊nt8 杞崲锛屽唴閮ㄤ粛鍏?int8锛岄€熷害鍩烘湰涓嶆崯
- **寮曟搸鏃犻渶鏀瑰姩**锛歠loat I/O 璧扮殑灏辨槸 `wrapAndAdd` 閲?`elemSize==4` 鐨勭幇鎴愬垎鏀?
杩欎篃璇存槑鍓嶉潰閭ｆ潯 act16锛?20 nnEval/s銆伮?62锛夊叾瀹炴槸缁曡繙璺€斺€旀纭殑瑙ｆ硶鍦?I/O 绫诲瀷涓婏紝涓嶅湪婵€娲讳綅瀹戒笂銆?*寰呭姙锛氭妸 tflite 閲忓寲娴佺▼鏀规垚 float32 I/O**锛?灞婃椂涓€浠芥潈閲嶅嵆鍙鐩栦换鎰?komi 涓斾繚鎸?int8 閫熷害銆?
### 閮ㄧ讲闄烽槺锛欰pp 閲嶈浼氬悓鏃舵墦鏂笁浠朵簨锛堝彂鐗堝繀鐪嬶級

App 閲嶆柊瀹夎鍚庡紩鎿庣獊鐒朵笉鑳界敤 SNPE/QNN锛屾帓鏌ヤ笅鏉ユ槸**涓変釜鐙珛闂鍙犲湪涓€璧?*锛?鑰屼笖鍓嶄袱涓殑鎶ラ敊閮芥寚鍚?skel 鍔犺浇澶辫触"锛屽緢瀹规槗璇垽锛?
| 鍙樺寲 | 鐥囩姸 | 淇硶 |
| --- | --- | --- |
| UID 浠?`u0_a389` 鍙樻垚 `u0_a390` | 鎴戜滑鎺ㄥ埌 `files/` 涓嬬殑鏂囦欢灞炰富涓嶅锛孉pp 璇讳笉鍒?| 鑴氭湰閲?*鍔ㄦ€佸彇** `stat -c %u:%g <appdir>`锛屼笉瑕佺‖缂栫爜 UID |
| `files/app/hexagon/` 鍙墿 QNN 鐨?skel | `libSnpeHtpV73Skel.so` 涓嶈浜嗭紙鍘熺増 App 璧?QNN锛屼笉甯?SNPE skel锛墊 琛?SNPE skel锛決NN 璺緞涓嶅彈褰卞搷 |
| `gtp.cfg` 琚噸缃?| `gtpForceMaxNNSize` 涓㈠け锛屽皬妫嬬洏鍙堝穿 | 閲嶈鍚庨噸鏂板啓鍏?|

**鏈€闅愯斀鐨勪竴涓?*锛歚ADSP_LIBRARY_PATH` 鍦?HYBRID 鏋勫缓閲屼細琚?*閲嶇疆**銆?瀹炴祴鏃ュ織椤哄簭锛堝悓涓€涓繘绋嬶級锛?
```
line 2  HYBRID: ADSP_LIBRARY_PATH = /data/data/<pkg>/files/app/hexagon  (鎴戜滑璁剧殑)
line 5  SNPE: incoming ADSP_LIBRARY_PATH = ;/system/lib/rfsa/adsp;...    (涓よ鍚庡氨琚敼鍥炲幓浜?
```

鍘熷洜鏄?LiteRT/QNN 鐨?`globalInitialize()` 鍦?dlopen 鏃朵細瑙﹀彂 **FastRPC 鐨勪竴娆℃€?鍒濆鍖?*锛屽畠璇诲畬 `ADSP_LIBRARY_PATH` 灏辨妸鍙橀噺**閲嶅啓鎴愬钩鍙伴粯璁ゅ€?*锛涗箣鍚?SNPE 鍚庣
鍐嶈宸茬粡澶櫄锛孌SP 姘歌繙鎵句笉鍒?skel锛坄loadRemoteSymbols failed with err 4000`锛夈€?瀵规瘮瀹為獙璇佹槑涓?skel 鏈韩鏃犲叧锛?*鍚屼竴涓?skel锛坢d5 鐩稿悓锛夌敤 `snpe-net-run` 鑳芥甯稿姞杞?*銆?
鐜板湪鐨勫鐞嗭紙`hybridbackend.cpp`锛夛細
- `resolveHexagonDir()` 浼樺厛**浠庤嚜韬簱璺緞鎺ㄥ** App 鐨?hexagon 鐩綍
  锛坄/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so` 鈫?`/data/data/<pkg>/files/app/hexagon`锛夛紝
  涓嶅啀淇′换琚敼鍐欒繃鐨勭户鎵垮€硷紱
- 涓€涓?`__attribute__((constructor))` 鍦?**main 涔嬪墠**璁剧疆涓€娆★紙FastRPC 鍙兘鍦?  浠讳綍鏄惧紡鍒濆鍖栦箣鍓嶅氨纰?DSP锛夛紱
- `globalInitialize()` 閲屽湪 LiteRT 涔嬪悗銆丼NPE 涔嬪墠**鍐嶆仮澶嶄竴娆?*銆?
**鍙︽湁涓ゆ潯鐜浜嬪疄鍊煎緱璁颁綇**锛?- **杩愯寮曟搸鐨?UID 浼氬奖鍝?DSP 璁块棶**锛氬悓涓€浠介厤缃敤 root 璺戞姤 568 鏉?skel 閿欒锛?  鎹㈡垚 App 鑷繁鐨?UID 璺戦檷鍒?2 鏉°€傛祴璇曞繀椤荤敤 App 鐨?UID 鎵嶆湁鎰忎箟銆?- **`files/` 涓嬫柊寤虹洰褰曠殑 SELinux label 浼氱己 App 鐨?MLS categories**
  锛圓pp 鑷繁鐨勬槸 `app_data_file:s0:c134,c257,c512,c768`锛屾柊寤虹殑鏄?`s0`锛夛紝
  `restorecon` 涔熻ˉ涓嶅洖鏉モ€斺€旇繖绫绘枃浠跺簲褰撶敱 App 鑷繁鍒涘缓锛屾垨鐢?  `chcon` 澶嶅埗 App 鐨勫畬鏁翠笂涓嬫枃銆?
**瀵瑰彂鐗堢殑缁撹**锛氬紩鎿庡繀椤?*鑷寘鍚?*鎴?*瀹屽叏鐢?App 鎻愪緵鐜**锛屼笉鑳戒緷璧?"鐢ㄦ埛璁惧涓婃伆濂藉瓨鍦ㄦ煇涓?skel"銆傚叿浣撴槸涓ゆ潯璺細
1. **鍙戝竷鍖呰嚜甯﹁繍琛屽簱**锛圫NPE 鍏ㄥ绾?125MB锛歚libSNPE.so` + `libSnpeHtpPrepare.so` +
   stub + skel锛屾ā鍨嬪寘瑙ｅ帇鍒?App 绉佹湁鐩綍鏃剁敱 App 鍒涘缓锛宭abel 鑷姩姝ｇ‘锛夛紱
2. **涓绘帹 tflite/QNN 璺緞**鈥斺€擜pp 鏈潵灏辫嚜甯﹀畬鏁?QNN 鏍堜笖鏃ュ父鍦ㄧ敤锛?   闆堕澶栦緷璧栵紝鑰屼笖 20b 涓?QNN 鏈潵灏辨瘮 SNPE 蹇紙1098 vs 944 nnEval/s锛夈€?
**鍙戠増鍓嶅繀椤诲仛鐨勯獙鏀?*锛氬湪涓€鍙?*骞插噣瀹夎**鐨勮澶囦笂璺戝畬鏁村洖褰掞紙閲嶈 鈫?閮ㄧ讲 鈫?瀹為檯瀵瑰眬锛夛紝鍥犱负鍦ㄥ紑鍙戞満涓?鐪嬭捣鏉ュソ鐨?鐜寰€寰€宸茬粡琚墜宸ユ敼杩囥€?
### 鏈€鑰楁椂鐨勪竴涓亣璞★細`su <uid>` 娴嬭瘯 鈮?App 鐪熷疄鐜

鎺掓煡"涓轰粈涔?dlc 鍔犺浇涓嶄簡"鏃讹紝`su <AppUid>` 璧风殑寮曟搸鎶ヤ簡鍑犲崈鏉?`library "libcdsprpc.so" not found ... in namespace (default)` + skel err4000锛?鎹杩戒簡 FastRPC銆丄DSP_LIBRARY_PATH銆丼ELinux label 涓€鏁磋疆銆?*杩欎簺澶辫触鏄祴璇?鏂规硶鏈韩閫犳垚鐨?*锛?
- `libcdsprpc.so`锛團astRPC 瀹㈡埛绔級**鏈潵灏卞湪** `/vendor/etc/public.libraries.txt`
  閲岋紝鐪熷疄 App 鐨?linker namespace 鍙互鎸夊悕璁块棶瀹冦€傝瘉鎹槸鏃堕棿绾匡細鐢ㄦ埛鍦?`00:52`
  鎶ュ憡"App 璺?20b tflite 姝ｅ父"锛岃€屾垜浠妸 `libcdsprpc.so` 澶嶅埗杩?App lib 鐩綍鏄?  `01:09` 鐨勪簨鈥斺€?*閭ｄ箣鍓?App lib 閲屾病鏈夎繖涓簱锛孉pp 鐓ф牱璺戦€氫簡 QNN/DSP**銆?- `su <uid>` 娲剧敓鐨勮繘绋嬬敤鐨勪笉鏄?App 鐨?classloader namespace锛氭寜鍚嶆悳涓嶅埌 vendor
  鍏紑搴擄紝缁濆璺緞 `/vendor/lib64/...` 涔熶細琚嫆銆傚悓鏍风殑浜岃繘鍒躲€佸悓鏍风殑妯″瀷锛?  `su` 璧锋潵婊″睆鎶ラ敊锛孉pp 閲岃窇寰楀ソ濂界殑銆?- 鐢辨锛屼箣鍓嶉偅鏉?`t12`锛坄SNPE inference execution failed`锛?0:41锛変篃鏄?`su`
  娴嬭瘯鐨勪骇鐗╋紝涓嶈兘褰撲綔"App 浼氬け璐?鐨勮瘉鎹紱`00:48:59` 閭ｆ"涓€鐩村垵濮嬪寲"鏇村彲鑳芥槸
  **11b 棣栨 HTP 缂栬瘧鎱?*锛?6MB transformer锛?鈥? 鍒嗛挓锛夛紝涓嶆槸宕╂簝銆?
**缁欏紩鎿庡姞鐨勮嚜鎰?*锛坄snpebackend.h: snpeEnsureFastrpcLoaded()`锛夛細鍚姩鏃跺厛鎸夊悕
`dlopen("libcdsprpc.so")`锛屽け璐ュ啀璇?`/data/data/<pkg>/files/lib/`锛坮elease 鍖呭彲鎶?搴撹В鍘嬪埌杩欓噷锛夊拰 `/vendor/lib64/` 缁濆璺緞锛岄兘涓嶈鎵嶆墦 WARNING锛涘箓绛夛紝涓斿湪绗竴娆?QNN/SNPE 鍒濆鍖栦箣鍓嶈窇銆傛敞鎰?**Android 涓嶅厑璁镐粠 App 绉佹湁鏁版嵁鐩綍 dlopen**鈥斺€斿疄娴?`files/lib` 涓嬪嵆浣?owner 鍜?SELinux label 鍏ㄥ涔熷姞杞藉け璐ワ紝鎵€浠ヨ繖鏉″彧鏄厹搴曪紝
鐪熸鐨勪繚璇佹槸鐪熷疄 App namespace 瀵瑰叕寮€搴撶殑璁块棶銆?
**娴嬭瘯瑙勭▼**锛堥伩鍏嶅啀娴垂鏃堕棿锛夛細
- 楠岃瘉"App 浼氫笉浼氬潖"蹇呴』**鍦?App 閲屾搷浣?*锛宍su <uid>` 鍙兘楠岃瘉寮曟搸鑷韩閫昏緫锛?- 棣栨鍔犺浇瑕佺粰 HTP 缂栬瘧鐣?鈥? 鍒嗛挓锛屽埆鎶?缂栬瘧涓?褰撴垚"鍗℃"锛?- App lib 鐩綍锛坄/data/app/...`锛塺oot 鍙啓浣?*閲嶈鍗充涪**鈥斺€斿嚒鏀捐繖閲岀殑鏂囦欢閮借
  鍋囪瀹冧細娑堝け銆?
### 鎬ц兘锛氬凡鍙嶈秴 BadukAI 鍘熺増锛堝悓鏈哄悓妯″瀷鍚屽満鏅級

鍚屾満瀵圭収锛堝皬绫?13 Pro / SM8550 / **20b 鏉冮噸**锛屽弻鏂归兘鏄?App 鍐呯疆鐨勯偅浠?`20b.tflite`锛夈€?**CPU 棰戠巼宸查攣姝?*锛坄performance` governor锛宮in=max锛屾俯搴?27掳C 鏃犻檷棰戯級锛?鍙ｅ緞涓?*绌虹洏銆? 绾跨▼銆佹瘡鎵嬫€濊€?8 绉掋€佽繛缁?10 鎵?*锛圙TP `time_settings 0 10 1`锛夛細

| | BadukAI 鍘熺増 | 鎴戜滑 |
| --- | --- | --- |
| 绌虹洏棣栨墜 | 1670 v/s | **2018 v/s锛?.21脳锛?* |
| 10 鎵嬪钩鍧?| 1670 v/s | **3112 v/s锛?.86脳锛?* |
| NN evals/s | 鈥?| 1066 |

鍘熷鏁版嵁锛坄Root visits` / `Time taken`锛屾潵鑷?`logSearchInfo`锛夛細

```
鎵? 鏃堕棿(s)  visits  NN rows   v/s
 1   8.007   16157     8577   2018   鈫?绌虹洏棣栨墜锛屼笌鍘熺増鍚屽満鏅? 2   8.008   16169     8540   2019
 3   8.007   13315     8576   1663
 4   8.008   17070     8578   2132
 5   8.007   23508     8568   2936
 6   8.007   24430     8572   3051
 7   8.007   28788     8475   3595
 8   8.006   39324     8520   4912
 9   8.008   45978     8465   5742
10   8.008   24435     8501   3051
鍚堣 80.072  249174    85372
```

**鎬庝箞璇昏繖浜涙暟**锛?
- **`v/s` 鍚紦瀛樺鐢?*锛屽悓涓€鎵嬬殑 `visits 梅 NN rows` 浠?1.88 娑ㄥ埌 5.43锛堝眬闈㈣秺涓嶅绉般€?  閲嶅瀛愭爲瓒婂皯锛屾瘮鍊艰秺楂橈級銆傛墍浠?v/s 鐨勬尝鍔紙1663 鈫?5742锛?*涓嶆槸閫熷害鍙樹簡**锛屾槸缂撳瓨鍛戒腑鐜囧彉浜嗐€?  鍚屾ā鍨嬪悓鎼滅储绠楁硶涓嬪師鐗堢殑缂撳瓨琛屼负涓€鑷达紝**v/s 瀵规瘮鎵嶆槸鍏钩鐨?*銆?- **`NN evals/s` 鎵嶆槸纭欢鎸囨爣**锛氬崄鎵嬪叏閮ㄧǔ瀹氬湪 1066锛堟瘡鎵?8465~8578 琛?梅 8s锛夛紝
  姝ｅソ椤剁潃 `runMutex` 閿佸唴 `input 0.01 + invoke 0.88 + read 0.02 = 0.91ms` 鈫?1099/s 鐨勫ぉ鑺辨澘銆?  璇存槑 8 涓?NN 绾跨▼宸叉妸 NPU 鎵撴弧銆?
**涓轰簡璁╁師鐗堢殑 1670 鍙瘮锛屾敞鎰忓畠娴嬬殑涔熸槸 v/s**锛堜笉鏄?nnEval/s锛夈€傛棭鏈?README 閲?"1637 evals/s" 涓?"544 evals/s" 鐨勫鐓ф妸涓や釜涓嶅悓鍙ｅ緞娣峰湪涓€璧蜂簡锛屽凡浣滃簾銆?
### 鑷爺閲忓寲妯″瀷鐨?v/s锛堝悓鍙ｅ緞瀹炴祴锛?
鎹㈢畻鍏崇郴锛?*`v/s = nnEval/s 脳 澶嶇敤绯绘暟锛坴isits 梅 NN rows锛塦**鈥斺€攏nEval/s 鏄‖浠?鍚炲悙锛屽鐢ㄧ郴鏁扮敱妫嬭矾鍐冲畾锛堝悓涓€鎵嬪唴閲嶅瀛愭爲璧?NN 缂撳瓨锛屼笉浜х敓琛岋級銆?
鍚屽彛寰勶紙绌虹洏銆? 绾跨▼銆佹瘡鎵?8 绉掋€?0 鎵嬶紝`logSearchInfoForChosenMove=true`銆?鍘绘帀 `maxVisits=500` 灏侀《鎵嶈兘鍚冨埌鏃堕棿棰勭畻锛夛紝鑷爺閲忓寲妯″瀷锛坕nvoke 0.81ms 蹇浘锛夛細

```
鎵?  鏃堕棿(s)  visits   NN rows   v/s
 1   8.008    11948     8863    1492   鈫?绌虹洏棣栨墜
 2   8.006    18643     8796    2329
 ...
10   8.003    26082     8789    3259
鍚堣 80.05   260166    87898   3250   鈫?10 鎵嬪钩鍧?rows/s = 1098锛堜笌 benchmarknn 鐨?1099 鍚诲悎锛?  澶嶇敤 = 2.96
```

| | 鎴戜滑锛堣嚜鐮旈噺鍖栵紝1098 rows/s锛?| 鍙傝€冩潈閲嶏紙1066 rows/s锛?|
| --- | --- | --- |
| 绌虹洏棣栨墜 | **~1470 v/s**锛堝鐢?1.33锛? 娆?1435~1501锛?| 2018 v/s锛堝鐢?1.88锛?|
| 10 鎵嬪钩鍧?| **3250 v/s**锛堝鐢?2.96锛?| 3112 v/s锛堝鐢?2.92锛?|

**璇绘硶**锛氱‖浠?rows/s 1098 > 1066銆?0 鎵嬪钩鍧?3250 > 3112锛岄€熷害杈炬爣锛?*绌虹洏棣栨墜
1470 < 2018 涓嶆槸 NPU 鎱?*锛坮ows/s 鍙嶈€屾洿楂橈級锛屾槸澶嶇敤绯绘暟鎺変簡鈥斺€旂┖鐩橀珮搴﹀绉帮紝
鍙傝€冩潈閲嶇殑鎼滅储鏍戦噸澶嶅瓙鏍戝锛堢紦瀛樺懡涓锛夛紝閲忓寲鍚庣瓥鐣ュ井鍙樸€佸绉板钩灞€琚墦鐮达紝
閲嶅瀛愭爲鍙樺皯銆傝繖鏄璺?鎼滅储琛屼负宸紓锛屽悓妯″瀷鍚岀畻娉曚笅涓嶅彲姣旀椂瑕佸厛鐪?rows/s銆?
### 杩?3 鍊嶆槸鎬庝箞杩藉洖鏉ョ殑

璧风偣 600 v/s锛坣nEval/s 涔熸槸 600锛岃鏄庡綋鏃跺畬鍏ㄦ病鏈夊苟琛岋級锛屼笁澶勬敼鍔細

1. **澶寸嚎绋嬫暟 4 鈫?1**锛坄nnhead.cpp`锛宑ommit `0492373b`锛?   `runMutex` 鎶婃暣娈典覆琛岋紝鍚屼竴鏃跺埢鍙湁涓€涓嚎绋嬪湪绠楀ご锛孫penMP 寮€ 4 涓嚎绋嬬函灞炵粰鑷繁鍔犳爡鏍忋€?   瀹炴祴鍗?NN 绾跨▼ 599 鈫?728 evals/s锛?21%锛夛紝澶氱嚎绋?644 鈫?741锛?15%锛夈€?
2. **`runMutex` 鏀剁獎鍒般€屽啓杈撳叆 鈫?invoke 鈫?璇昏緭鍑恒€?*锛坈ommit `fc45143a`锛?   澶村拰绛栫暐缁勮鍙 per-thread 鐨?`outputTensors`/`raw`锛坄createComputeHandle` 姣忎釜
   NN server 绾跨▼鍚勪竴浠斤紝瑙?`nneval.cpp:675`锛夛紝绉诲埌閿佸鍗冲彲涓庡埆鐨勭嚎绋嬬殑 NPU 鎺ㄧ悊閲嶅彔銆?   澶氱嚎绋?742 鈫?**1070 evals/s锛?44%锛?*锛屼笖 `sum-of-per-thread 鈮?wall`锛堜箣鍓?5955 vs 742锛?   8 鍊嶅樊璺濆叏鍦ㄦ帓闃燂級銆傝緭鍑洪€愪綅鏍￠獙涓嶅彉锛坄max_abs_diff = 0.0`锛夈€?   **鏇剧粡鏀剁獎鍒板彧鍖?Invoke 灏辨寕姝?120s锛岀湡鍑舵槸 `HeadPool::run()` 鐨勫崟涓€ job 妲戒綅**
   锛堜袱涓嚎绋嬩簰鐩歌鐩?`job_`/`remaining_`锛宍cvDone_` 姘歌繙绛変笉鍒帮級锛屼笉鏄?QNN 骞跺彂杩?delegate
   鈥斺€?鏃ф敞閲婂綊鍥犻敊浜嗭紝鐜板凡缁?`HeadPool` 鍗曠嫭鍔?`concurrentMtx_`銆?
3. **榛樿 `numSearchThreads = 8`**锛坈ommit `1cbf548c`锛夛紝涓庡弬鑰?App 瀵归綈锛岃 `gtp_example.cfg`銆?
### 鍓╀綑鐡堕锛歚invoke 0.88ms`锛屽凡璐磋繎 NPU 绠楀姏涓婇檺

```
閿佸唴: input 0.01 + invoke 0.88 + read 0.02 = 0.91ms 鈫?澶╄姳鏉?1099 nnEval/s锛堝疄娴?1066锛?閿佸: head 1.13ms 鈫?5 澶ф牳 / 1.13ms 鈮?4425/s锛屼笉鍐嶆槸闄愬埗
```

宸叉帓闄ょ殑鏂瑰悜锛堥兘瀹炴祴杩囷紝鍒啀璇曪級锛?
- **QNN delegate 鍙傛暟**锛歚htp_performance_mode` 鎵?0/1/2/3/5 鈫?invoke 3.23/0.97/**0.91**/0.97/2.58ms锛?  鎴戜滑榛樿鐨?2锛圫USTAINED锛夊凡鏄渶浼橈紱`htp_use_conv_hmx` 0/1銆乣htp_optimization_strategy` 0/2/3 鍏ㄥ钩銆?- **NNAPI**锛氳澶囨槸 **Android 16锛圫DK 36锛夛紝NNAPI 杩愯鏃跺凡琚Щ闄?*锛堝叏绯荤粺鍙墿 11KB 鐨?  `libneuralnetworks_packageinfo.so`锛夈€傚師鐗堢殑 `StatefulNnApiDelegate` 鍦ㄨ繖鍙版満鍣ㄤ笂鍚屾牱涓嶅彲鐢紝
  瀹冪殑 gtp_logs 鏄剧ず鍥為€€ Eigen CPU鈥斺€?*README 鏃╂湡"鍘熺増璧?NNAPI 鎵€浠ュ揩"鐨勭寽娴嬩笉鎴愮珛**銆?- **SNPE / `.dlc`**锛欰pp 鑷甫鐨?`kata1-tf3-b11c768*.dlc` 鍦?`Build` 闃舵澶辫触
  锛坄No backend could validate Op=... Type=RmsNorm`锛屼笁涓悗绔兘涓嶈锛夛紝鍘熺増 App 鍚屾牱澶辫触
  锛堝叾 gtp_logs 鐨?`No SNPE model created` 灏辨槸杩欎釜锛夈€備富鏈轰笂鍙湁杩愯鏃?`libSNPE.so`锛?  **娌℃湁 `snpe-onnx-to-dlc` 杞崲鍣?*锛堝畼鏂?SDK 闇€ Qualcomm 璐﹀彿锛夛紝閫犱笉鍑烘柊 dlc銆?- **閲忓寲**锛氶偅浠?`20b.tflite` **鍐呴儴鏈潵灏辨槸 int8**锛?45 涓?int8 寮犻噺锛屽彧鏈?4 杈撳叆 1 杈撳嚭鏄?  float32锛夈€傚啀閲忓寲涓€娆℃潈閲嶄竴涓瓧鑺備笉鍙橈紝鍙妸 I/O 涔熻浆鎴?int8銆佹暟鍊奸€€鍖栧埌 corr 0.987锛屾敹鐩婁负闆躲€?- **鎵归噺锛坆atch>1锛?*锛氱敤銆屽彧鍓?conv1銆嶇殑鍥炬祴鍑?QNN 姣忔 invoke 鐨?*鍥哄畾寮€閿€鍙湁 0.12ms**锛?  鎽?4 琛屾瘡琛岀渷 0.09ms锛?.88 鈫?0.79ms锛岀害 10%锛夛紝浠ｄ环鍗存槸鏀瑰浘 + 鏀瑰悗绔?+ 鏀?batch policy锛?  **涓嶅€煎緱**銆俙NN avg batch size` 瀹炴祴鎭掍负 1.00093锛屼篃鍗拌瘉鎵归噺浠庢湭鍙戠敓銆?
### 鑷爺閲忓寲锛堝畼缃?20b 鈫?int8锛夛細1099 evals/s锛屽弽瓒呰€佹ā鍨?
鑷繁杞殑 20b int8 鍏ㄩ摼璺窇閫氬悗锛堣浆鎹㈤摼鏉¤涓嬫枃锛夛紝鎬ц兘婕旇繘涓庡鐓э細

| 闃舵 | invoke | nnEval/s | 绮惧害 corr锛坴s f32 婧愶級 |
| --- | --- | --- | --- |
| float32 | 2.64 ms | ~364 | 鈥?|
| 鍙噺 CONV 鐨?int8 | 2.23 ms | 鈥?| 0.99691 鈥?|
| 鍏ㄧ畻瀛?int8锛堝绉版縺娲伙級 | 1.41 ms | 663 | 0.99040 |
| + `htp_use_fold_relu=1`锛堝凡榛樿锛?| 1.35 ms | 691 | 0.99040 |
| + 婵€娲绘敼闈炲绉帮紙`symmetric: False`锛?| 0.95 ms | 943 | 0.99333 鈫?|
| **+ 婊＄洏璧板厤鎺╃爜蹇浘锛堝弻妯″瀷娲惧彂锛?* | **0.81 ms** | **1099** | 鍚屼笂锛堟弧鐩橀€愪綅涓€鑷达級 |
| 鍙傝€冩ā鍨嬶紙鑰?App 鐨?`20b.tflite`锛?| 0.88 ms | 1070 | 鈥?|

鈥?conv-only 琛屾槸鏃╂湡涓€娆℃€ц剼鏈祴寰楋紱鍏朵綑 corr 鍧囧彲鐢ㄩ殢浠撳簱鐨?`scripts/verify_int8.py m_f32.tflite m_int8.tflite` 鍘熸牱澶嶇幇锛堝唴缃瀛愯緭鍏ワ紱
涓庢棫鍙ｅ緞鐩稿樊 卤0.0015锛岀粨璁轰笉鍙橈級銆?
**鍙屾ā鍨嬫淳鍙?*锛堝紩鎿庣壒鎬э紝`cpp/neuralnet/litertbackend.cpp`锛夛細瀹樻柟瀵煎嚭姣忓潡鍋?43 涓?鍏ㄥ紶閲忔帺鐮佷箻娉曪紙鑰佹ā鍨嬩竴涓兘娌℃湁锛岃繖鏄畠鍓╀笅鐨勭粨鏋勬€т紭鍔匡級锛岃€?**19脳19 婊＄洏鏃?mask 鍏ㄤ负 1锛岃繖浜涗箻娉曞叏鏄亽绛夊彉鎹?*銆傚紩鎿庡惎鍔ㄦ椂鑻ュ彂鐜板悓鐩綍 `20b_maskless.tflite`
锛堟妸閭?43 涓箻娉曚粠鍥鹃噷鍒犳帀鐨勫彉浣擄紝I/O 寮犻噺鍚嶄笌涓诲浘涓€鑷存墠鍚敤锛夛紝姣忎釜 eval 鍓嶆鏌?spatial 绗?0 閫氶亾鏄惁鍏ㄩ潪闆讹細婊＄洏 `swap` 鍒板揩鍥撅紝灏忔鐩樼暀鍦ㄤ富鍥锯€斺€?*`vector::swap`
O(1)锛屾墍鏈夊啓鍏ョ偣闆舵敼鍔?*銆傚疄娴嬶細19脳19 = 0.81ms / **1099**锛堝弽瓒?1070锛夛紝
9脳9 = 0.96ms 姝ｇ‘鍥為€€涓诲浘銆傛暟鍊硷細婊＄洏涓ゅ浘閫愪綅涓€鑷达紙蹇浘灏辨槸鍒犳帀鎭掔瓑涔樻硶锛夛紝
灏忔鐩樺彧璧颁富鍥撅紝瀹屽叏姝ｇ‘銆?
**蹇浘鎬庝箞閫?*锛堜竴鏉″懡浠ら摼锛屼骇鐗╂斁涓诲浘鍚岀洰褰曪級锛?1. 鍦?ONNX 涓婂垹鎺?*鎵€鏈夋搷浣滄暟鍚?`InputMask` 鐨?`Mul`**鈥斺€旀瘡涓殑娑堣垂鑰呮敼鎺ュ埌
   鍙︿竴涓緭鍏ワ紙鎺╃爜琚箍鎾紝鍒犳帀鍚庢暟鎹祦涓嶆柇锛夛紝`onnx.checker` 杩囦簡鍐嶅瓨锛?2. 璧颁笌涓诲浘瀹屽叏鐩稿悓鐨?`onnx2tf 鈫?MLIR 杞崲 鈫?quantize_tflite.py`锛堝悓鏍风殑
   `symmetric: False` recipe锛夛紝浜х墿鍛藉悕 `20b_maskless.tflite`锛?3. 寮犻噺鍚?涓暟蹇呴』涓庝富鍥句竴鑷达紙鍚屾簮杞崲澶╃劧涓€鑷达級锛屽紩鎿庣粦瀹氭椂杩樹細閫愬悕澶嶆牳锛?   瀵逛笉涓婅嚜鍔ㄧ鐢ㄥ揩鍥俱€?*涓嶈**缁欏畠閰?`.bin.gz`鈥斺€斿ご鏉冮噸浠嶄粠涓诲浘鐨?sidecar 璇汇€?
**灏忔鐩樿璺戣捣鏉ヨ繕闇€瑕佷袱涓厤缃?*锛堟棦鏈夎涓猴紝涓庢湰鐗规€ф棤鍏筹級锛歂N 缂撳啿灏哄榛樿鍙?瀵瑰眬灏哄锛岃€屽浘鍥哄畾 19脳19锛屽绾︽鏌ヤ細涓嶅尮閰嶁€斺€攃onfig 閲屽姞
`maxBoardSizeForNNBuffer = 19` + `requireMaxBoardSize = false`锛坄setup.cpp:136-159`锛夈€?
**鏍瑰洜锛堟渶鍚庝竴涓亣璁撅紝涔熸槸鐪熷嚩锛夛細婵€娲荤殑 zeroPoint銆?* 涔嬪墠鐨勯噺鍖?recipe 娌″啓
`symmetric` 瀛楁锛宎eq 榛樿瀵圭О鏂规 鈫?鎵€鏈夊嵎绉緭鍏?杈撳嚭 `zp=0`銆備絾 ReLU 鍚庣殑婵€娲绘槸
闈炶礋鏁版嵁锛屽绉伴噺鍖栨妸閲忕▼鐧界櫧娴垂涓€鍗婏紙绮惧害锛夛紝鏇村叧閿殑鏄?*瀹冭 QNN/HTP 璧颁簡鍙︿竴鏉?int8 鍗风Н鍐呮牳璺緞**鈥斺€斿疄娴嬩粎姝や竴椤瑰氨宸?0.40 ms锛?.35 鈫?0.95锛夛紝鑰屼笖鏀规垚闈炲绉板悗
绮惧害鍚屾椂鍙樺ソ锛坈orr 0.9916 鈫?0.9939锛宮ax_abs 6.32 鈫?4.37锛屽嵎绉緭鍏?zp 鍙樻垚 鈭?28锛?涓庡弬鑰冩ā鍨嬪舰鎬佷竴鑷达級銆傛潈閲嶄繚鎸佸绉帮紙TFLite 鍙屾柟绾﹀畾锛夈€備慨姝ｅ湪
`scripts/quantize_tflite.py` 鐨?`symmetric: False`銆?
**杩欎釜鍙戠幇瑙ｉ噴浜嗘鍓嶆墍鏈夌煕鐩?*锛?
- f32 閫愮畻瀛?profiling 鏄剧ず"涓よ竟鍗风Н cycles 鐩哥瓑"鈥斺€斿洜涓?f32/fp16 鏍规湰娌℃湁 zp 杩欏洖浜嬶紝
  鍙湁 int8 鎵嶈俯杩欎釜鍧戯紱
- 鎵€鏈夌粨鏋勫亣璁撅紙鑺傜偣鏁般€佹祦閲忋€佸綊绾︽敼鍐欍€佸垹绌虹畻瀛愩€佸壀姝诲紶閲忋€佹竻鍔ㄦ€?shape銆?  relu 鎸綅缃€丵NN 鍚勭鍙傛暟锛夊叏閮ㄦ棤鏁堚€斺€旀垚鏈笉鍦ㄥ浘缁撴瀯锛屽湪**鍐呮牳閫夋嫨**锛?- 绮惧害涓€鐩村彧鏈?0.96-0.99鈥斺€斿绉版柟妗堟氮璐圭殑閲忕▼銆?
**璇婃柇杩囩▼涓缓绔嬬殑寮曟搸渚ф垚鏈ā鍨?*锛堜緵鍚庣画鍙傝€冿紝鍧囧湪閿侀涓嬪疄娴嬶級锛?
```
鍥哄畾寮€閿€锛坈onv1-only 鍥撅級             0.12 ms
鍚堟垚 10脳[256,256,3,3] 鍗风Н閾?         0.32 ms  鈫?姣忓嵎绉?~22 碌s锛?0.7 TMAC/s锛屼笌鍙傝€冪浉褰擄級
43 涓帺鐮佷箻娉曪紙鍏ㄥ紶閲忥紝~3.7碌s/涓級     0.16 ms   鈫?鍙傝€冩ā鍨嬪畬鍏ㄦ病鏈夋帺鐮佷箻娉曪紙0 涓級
21 涓?norm1 bias ADD                   0.04 ms
44 涓?RELU                             0.03 ms
```

鍙傝€冩ā鍨?*涓嶅仛閫愬潡鎺╃爜涔樻硶**锛堝畠鐨勬帺鐮佸紶閲忓彧鍠?1 涓嵎绉紱鎴戜滑 44 涓紝鏉ヨ嚜瀹樻柟
dumponnx 瀵煎嚭鐨勭粨鏋勶級锛岃繖鏄墿涓嬬殑 ~0.07ms 宸窛锛?.95 vs 0.88锛夌殑涓昏鏉ユ簮鈥斺€?QNN 鏈?`Add_conv`锛堟畫宸彲铻嶏級浣嗘病鏈?`Mul_conv`锛堝姩鎬佹帺鐮佹棤娉曡瀺杩涘嵎绉級锛?杩欓儴鍒嗘槸**鏋舵瀯鎬?*鐨勶紝鏀瑰浘鏀逛笉鎺夈€?
**鍙傝€冩ā鍨嬬殑閲忓寲鏂瑰紡**锛堝鐓х敤锛屾爣鍑?TFLite 娴佺▼鐨勬暀绉戜功褰㈡€侊級锛?
- float32 杈撳叆 脳4銆佽緭鍑?脳1 + 鍥惧唴 `QUANTIZE脳4 / DEQUANTIZE脳1`
  = `tf.lite.TFLiteConverter` 鍏ㄦ暣鏁伴噺鍖栫殑**榛樿杈撳嚭**锛坄optimizations=[DEFAULT]` +
  `representative_dataset`锛屼笉鏀?`inference_input_type` 灏辨槸娴偣 I/O锛夛紱
- metadata 鍙湁 `min_runtime_version`锛堝畼鏂硅浆鎹㈠櫒鍐欑殑锛夛紝鏃?signatureDef銆佹棤鍔ㄦ€?shape銆?
**瀹冨揩鐨勬牴婧愭槸缃戠粶鏈韩涓嶅悓锛屼笉鏄噺鍖栧伐鍏?*锛?
| | 鍙傝€冩ā鍨?| 鎴戜滑锛堝畼缃?kata1-20b锛?|
| --- | --- | --- |
| 妯″瀷鍚?| `swa_model`锛堣嚜瀹?TF 绠＄嚎锛?| `g170-b20c256x2-s5303129600-d1228401921` |
| 鍙傛暟閲?| **24.92 M**锛堝叏閮ㄦ椿鏉冮噸锛? 姝绘暟鎹級 | **23.41 M**锛坉umponnx 鎶?23,483,463 鉁擄級 |
| 3 澶勫叏灞€姹犲寲 | **绌洪棿閲戝瓧濉?*锛歁AX_POOL 19鈫?0鈫?鈫?鈫? + 15脳`[64,3,3,64]` 灏忓嵎绉?| ReduceSum/ReduceMax 鐩存帴褰掔害 |
| norm 浣嶇疆 | 鎸傚湪鍗风Н杈撳嚭涓婏紙bias 鎶樿繘 conv锛宺elu 钀藉湪**甯搁噺** MUL 涓婏紝鍏ㄥ昂瀵?ADD 浠?21 涓級 | 鎸傚湪娈嬪樊娴佷笂锛?2 涓叏灏哄 ADD锛?|
| 鍒囬€氶亾 | STRIDED_SLICE 鍏堝垏 192/64 鍐嶅仛灏忓嵎绉?| 鐩存帴鍏ㄩ€氶亾鍗风Н |

涓よ竟鎻忚堪绗﹀嵈鍐欑潃鍚屼竴涓悕瀛椻€斺€?*鍙傛暟閲忎笌缁撴瀯閮藉涓嶄笂锛屾牴鏈笉鏄悓涓€涓綉缁?*銆?
**宸叉帓闄ょ殑鏂瑰悜锛堟瘡鏉￠兘鏈夊疄娴嬫暟鎹紝鍒啀璇曪級**锛?
- **QNN delegate 鍙傛暟**锛歚htp_performance_mode` 0/1/2/3/5銆乣htp_use_conv_hmx`銆?  `htp_optimization_strategy` 0/2/3銆乣htp_precision` 0/1/2 鍏ㄥ钩锛涘彧鏈?  `htp_use_fold_relu=1` 鏈夋晥锛堚垝4%锛屽凡榛樿锛夈€?- **闃诲绛夊緟**锛歩nvoke 鏈熼棿绾跨▼ CPU 鏃堕棿 = 澧欓挓锛堜袱杈归兘鏄級锛屼笉鏄湪绛?DSP 杩斿洖銆?- **CPU fallback**锛?81/181 濮旀墭銆? 鍒嗗尯锛孮NN 鏃ュ織寮€鍒?level 4 鏃犱换浣?fallback 瀛楁牱銆?- **鑺傜偣鏁?/ 娴侀噺 / 閲忓寲绮掑害**锛氬潎閫愰」姣斿锛屼竴鑷存垨鎴戜滑鏇村皯銆?- **鍥剧粨鏋勬敼鍐?*锛堟瘡椤归兘楠岃瘉鏁板€肩瓑浠峰悗瀹炴祴锛夛細褰掔害鈫掓睜鍖栥€佹憳 93 涓┖ QUANTIZE銆?  姝诲紶閲?404鈫?11 鍓灊銆佹竻 173 涓姩鎬?`shape_signature`銆佹竻 signatureDefs/hasRank銆?  鍏虫瘡娆?`AllocateTensors`銆乶orm 鎶樿繘鍗风Н銆乺elu 浠?ADD 鎸埌 mask-MUL 鈥斺€?**鍏ㄩ儴鏃犲彉鍖?*锛?  鍒?21 涓?norm1 bias ADD 鍙€?0.04 ms锛涘弽鍚戞彃 44 涓?`MUL(1.0)+RELU` 瀵归綈鑰佹ā鍨嬪舰鎬?  鍙嶈€?+0.05 ms锛堝厓绱犵骇绠楀瓙鍦?int8 涓嬫湰鏉ュ氨渚垮疁锛夈€?- **QNN tiling 璀﹀憡**锛氫袱杈逛竴鏍峰锛?48 vs 144锛夛紝涓嶆槸鎴戜滑鐙湁鐨勯棶棰樸€?- **宸ュ叿**锛歈NN `profiling=1` 闇€瑕?delegate 娌¤鐨?reporter锛涙湰鏈?simpleperf 浜嬩欢鍏ㄨ绂侊紱
  QNN CPU 鍚庣 `delegate application failure`鈥斺€?*涓夋潯鐪嬪唴閮ㄧ殑璺兘鏂簡**銆?
### 閫愮畻瀛?profiling锛氬樊璺濅笉鍦ㄥ嵎绉紝鍦ㄦ病琚瀺鍚堢殑鍏ㄥ紶閲?RELU

涓婇潰"涓夋潯鐪嬪唴閮ㄧ殑璺兘鏂簡"鏄綋鏃剁殑鐘舵€侊紝鍚庢潵鎵惧埌浜嗙鍥涙潯璺€斺€?*涓嶉渶瑕?Qualcomm 璐﹀彿**锛?
**QAIRT锛圦NN锛塖DK 绀惧尯鐗堟湁鍏嶇櫥褰曠洿閾?*锛坰herpa 鏂囨。缁欑殑锛?.4 GB锛?3 MB/s 涓嬪畬锛夛細

```
https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.40.0.251030/v2.40.0.251030.zip
```

鍖呴噷 QNN 宸ュ叿銆丼NPE 宸ュ叿锛堝惈 `snpe-onnx-to-dlc`锛岃ˉ涓婇樁娈?3 缂虹殑杞崲鍣級銆乤arch64-android 鐗?`qnn-net-run`/`qnn-profile-viewer`銆乭exagon-v66~v81 skel 鍏ㄩ綈銆傝В鍘嬪埌 `D:\DS\tools\qairt\`銆?
**浠?.tflite 鍒伴€愮畻瀛?cycle 鐨勫畬鏁撮摼鏉?*锛堟瘡涓€姝ラ兘韪╄繃鍧戯紝鑴氭湰鍦?`D:\DS\tools\qairt\work\`锛夛細

```
1. int8 tflite 鈫?f32        dequant_tflite.py
   锛坅eq 鍑烘潵鐨?per-channel int8 杞笉浜?onnx锛涢『甯﹁ˉ绌?shape 瀛楁鈥斺€?     鍘熷 20b.tflite 閲屽氨鏈?shape 缂哄け鐨勫紶閲忥紝TFLite 瀹瑰繊浣嗚浆鎹㈠櫒涓嶅蹇嶏級
2. tflite 鈫?onnx            tflite2onnx 0.4.1 + 鍥涗釜琛ヤ竵
   路 fakeBroadcast 鍚屽悕 helper 寮犻噺鎾炶溅 鈫?姣忔璋冪敤鍞竴鍛藉悕锛坰ite-packages/op/binary.py锛?   路 鏃?DIV 鏀寔锛坥pcode 42锛夆啋 鍔犺繘 TypeMapping
   路 PAD 鐨?pads 甯搁噺琚涓?PAD 鍏变韩锛岀浜屾杩涙潵 shape 宸茶鎽婂钩 鈫?鍔犲箓绛夊畧鍗紙op/padding.py锛?   路 strided_slice 鐨?ends 甯?TFLite mask 璇箟锛?/22 = "鍒板ご"锛夛紝ONNX 鏃?mask 鈫?     鎸夊０鏄庣殑杈撳嚭褰㈢姸閲嶅缓 ends锛堝惁鍒?dim0 鍒囨垚 [0:0]锛屽舰鐘舵帹鏂洿鎺ュけ璐ワ級
   鈥斺€?QAIRT Windows 鍖呯殑 tflite 鍓嶇鏍规湰涓嶈兘鐢細瀹冪户鎵?relay 鍓嶇锛岃 tvm_runtime.dll锛?     鑰岃繖涓寘鍙甫浜?Linux 鐨?libtvm.so锛?5 MB锛夛紝娌″甫 Windows dll
3. onnx 鈫?QNN                qnn-onnx-converter锛圤NNX 鍓嶇涓?import tvm锛?   鈫?model.cpp + model.bin锛坱ar锛屽唴鍚?*.raw 鏉冮噸锛?4. 缂?aarch64-android 妯″瀷搴? build_model_so.py
   锛坬nn-model-lib-generator 鍦?Windows 涓婂啓姝?is_available()=Linux 涓旂敤 `export`锛?     鐩存帴鐢?NDK clang 鎵嬪姩澶嶅埢 Android.mk锛? 涓?cpp + 姣忎釜 .raw 鐢?     llvm-objcopy -I binary 杞?.o鈥斺€旇緭鍏ヨ矾寰勫繀椤绘槸 obj/binary/X.raw锛?     绗﹀彿鍚?_binary_obj_binary_X_raw_start 鎵嶅拰鐢熸垚鐨?cpp 瀵瑰緱涓婏級
5. 璁惧涓婅窇                 qnn-net-run --profiling_level detailed
   路 skel 蹇呴』鏄?**v73**锛圫M8550 = 8 Gen 2 = Hexagon V73锛屼笉鏄?V75锛佺敤閿欑洿鎺?Device Creation failure锛?   路 qnn-profile-viewer 鈫?CSV锛堝惈姣忎釜 OpId 鐨?CYCLES 纭欢璁℃暟鍣級
```

**缁撹锛堟瘡妯″瀷 20 娆℃帹鐞嗭紝鍙栫‖浠?cycle 璁℃暟锛?*锛?
| | 鎴戜滑 | 鑰佹ā鍨?|
| --- | --- | --- |
| **鍗风Н锛堝惈铻嶅悎鍧楋級鎬?cycles** | **3.01 M** | **2.96 M** 鈫?宸?1.6%锛?*鍗风Н娌￠棶棰?* |
| 鐙珛 RELU | **1.93 M**锛?8 涓紝鍧?40K锛?| 1.22 M锛?6 涓紝鍧?**14K**锛?|
| **鈮?0K cycle 鐨勭嫭绔嬪厓绱犵骇绠楀瓙** | **25 涓?= 2.13 M** | **8 涓?= 0.53 M** |
| 鎬?cycles | **6.23 M** | **4.97 M**锛堟垜浠?+25%锛?|

**宸窛鍑犱箮鍏ㄩ儴鏉ヨ嚜"娌¤铻嶅悎鐨勫叏寮犻噺鍏冪礌绾х畻瀛?**锛?.13M 鈭?0.53M = 1.60M 鈮?鎬诲樊 1.26M锛夛紝
鍗风Н璐＄尞 鈮?0銆?*杩欎慨姝ｄ簡鏈枃妗ｆ棭鍏?鎴戜滑鐨勫嵎绉唴鏍告參 1.75 鍊?鐨勯敊璇綊鍥?*鈥斺€旈偅鏄敤
"invoke 鍑忓幓浼扮畻鐨勫厓绱犵骇寮€閿€"鍊掓帹鐨勶紝鎶婂厓绱犵骇鐨勬垚鏈敊璁板埌浜嗗嵎绉ご涓娿€?
**鏍瑰洜鏄粨鏋?*锛氱湅鑰佹ā鍨嬬殑绠楀瓙鍚嶅氨鏄庣櫧鈥斺€擿swa_model_add_36_Conv2D_64_mul_49_add_36_ReadVariableOp1`
鏄?QNN 铻嶅悎鍑虹殑涓€涓潡锛坅dd+conv+mul+add 鍚屼竴鍐呮牳锛夈€傚畠鐨?norm 鏄?`CONV 鈫?MUL(scale)+RELU`锛宺elu 绱ц创鍗风Н 鈫?铻嶈繘鍘伙紱鎴戜滑鐨?norm1 鏄?`娈嬪樊 鈫?ADD(bias)+RELU 鈫?MUL(mask) 鈫?CONV`锛?*relu 鍓嶉潰鏄?ADD銆佸悗闈㈤殧鐫€ mask-MUL锛?涓よ竟閮芥帴涓嶄笂锛孮NN 鍙兘鍗曞紑鍐呮牳**鈥斺€旀瘡涓?鈮?2K cycle锛?9脳19脳256 = 92416 鍏冪礌 鈮?1 cycle/鍏冪礌锛?鏁村紶閲忚鍐欎竴閬嶏級銆傝繖涓庡紩鎿庨噷鐨勮娴嬪惢鍚堬細鍥惧噯澶囨棩蹇?`q::ReluMinMax` 琚垏 **107 娆?*锛岃€佹ā鍨?**0 娆?*銆?
娉ㄦ剰鏈疄楠屾槸 **f32**锛坧er-channel int8 杞笉浜?onnx锛屽彧鑳藉弽閲忓寲鍚庢瘮锛夛紝寮曟搸璺戠殑鏄?int8鈥斺€?int8 涓?RELU 鏇翠究瀹滐紙寮曟搸閲?`fold_relu` 鍙渷 4% 灏辨槸杩欎釜鍘熷洜锛夈€?**杩欎釜 f32 瀹為獙鍚庢潵琚紩鎿庝晶鐨?int8 璇婃柇鍙栦唬浜?*锛氱湡姝ｇ殑宸窛鏍瑰洜鏄縺娲婚噺鍖栫敤浜嗗绉?鏂规锛坺p=0锛夊鑷?HTP 璧版參鍐呮牳锛岃涓婃枃銆岃嚜鐮旈噺鍖栥€嶄竴鑺傗€斺€攆32/fp16 娌℃湁 zp 姒傚康锛?鎵€浠ヨ繖涓疄楠屾案杩滅湅涓嶅埌鐪熷嚩锛岀暀鐫€鏄负浜嗚鏄?缁撴瀯鍋囪涓轰粈涔堝叏閮ㄦ墤绌?銆?
**娴嬮噺鏂规硶涓婄殑鍧戯紙閲嶈锛?*锛氬畨鍗撻粯璁?`walt` 璋冨害鍣?+ DVFS + 鐑檷棰戯紝**涓嶉攣棰戠殑 benchmark 娌℃湁鍙傝€冧环鍊?*
鈥斺€?鍚屼竴浜岃繘鍒躲€佸悓涓€閰嶇疆杩炶窇涓夋鑳藉樊 2 鍊嶏紙瀹炴祴 192/192/234 evals/s锛屽彟鏈?186 vs 361 鐨勬洿澶稿紶鎯呭喌锛夈€?閿侀鑴氭湰鍜?cycles/eval 瀹氫綅娉曡鍦?skill `android-npu-tflite-delegate`銆?
## 鏋舵瀯

```
App 鈹€鈹€stdin/stdout鈹€鈹€> libkatago.so锛堢嫭绔嬭繘绋嬶紝PIE 鍙墽琛岋級
                        鈹溾攢鈹€ GTP 鍛戒护瑙ｆ瀽锛堜笂娓?cpp/command锛?                        鈹溾攢鈹€ MCTS 鎼滅储锛堜笂娓?cpp/search锛?                        鈹斺攢鈹€ NNInterface 鍒嗘淳锛坣neval.cpp锛?                             鈹溾攢鈹€ 鐪熸潈閲?.bin.gz  鈫?Eigen      锛圢euralNetEigen锛?                             鈹溾攢鈹€ 瀛樻牴 + .tflite  鈫?TFLite/QNN   锛圢euralNetLiteRT锛?                             鈹斺攢鈹€ 瀛樻牴 + .dlc     鈫?SNPE/HTP   锛圢euralNetSNPE锛?```

涓変釜鍚庣鍚屾椂缂栬繘涓€涓簩杩涘埗锛屾寜妯″瀷鏂囦欢褰㈡€佸湪杩愯鏃堕€夋嫨銆傞€夊瓙杩涚▼鑰岄潪鍚岃繘绋?JNI 鐨勭悊鐢辫
[`docs/architecture.md`](docs/architecture.md)銆?
## 鐩綍

| 璺緞 | 璇存槑 |
| --- | --- |
| `cpp/` | 涓婃父 KataGo 婧愮爜锛堟湭鏀瑰姩锛?|
| `cpp/neuralnet/litertbackend.{h,cpp}` | **鏂板**锛歍FLite + QNN 鍚庣锛岃 `.tflite`锛堟枃浠跺悕涓?`USE_LITERT_BACKEND` 瀹忎负鍘嗗彶鍛藉悕锛屽疄闄呰蛋鍘熺敓 `libtensorflowlite.so`锛岄潪 LiteRT锛?|
| `cpp/neuralnet/snpebackend.{h,cpp}` | **鏂板**锛歋NPE 鍚庣锛岃 `.dlc` |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | **鏂板**锛氫笁鍚庣鍒嗘淳灞傦紝鎻愪緵 `NeuralNet::` |
| `docs/` | 璁捐涓庢瀯寤烘枃妗?|
| `docs/upstream/` | 涓婃父鍘熷鏂囨。蹇収 |
| `scripts/` | 浜ゅ弶缂栬瘧涓庣湡鏈洪獙璇佽剼鏈?|

## 鏋勫缓

闇€瑕?Android NDK r27c銆丆Make 3.22+銆丯inja銆丒igen 3.4.0銆傝瑙?[`docs/building.md`](docs/building.md)銆?
```bash
# 绾?CPU锛屽厛楠岃瘉宸ュ叿閾?BACKEND=EIGEN scripts/build-android.sh

# 瀹屾暣鍚庣
scripts/build-android.sh
```

杈撳嚭 `build-android/arm64-v8a/libkatago.so`銆?
鏋勫缓鏈熷彧闇€瑕?NDK + CMake + Ninja + Eigen锛屼笉闇€瑕佷换浣?LiteRT/TFLite SDK鈥斺€?TFLite 涓?QNN 杩愯搴撻兘鏄繍琛屾湡 `dlopen` 鐨勶紝涓嶅弬涓庣紪璇戙€?
## 涓庝笂娓哥殑鍏崇郴

- 涓婃父锛歔`lightvector/KataGo`](https://github.com/lightvector/KataGo)锛孧IT
- 鍩虹嚎锛歚v1.18.2` = `fd0723fdbc0e9d82cf269c9630af8c27c57c07c4`
- 绛栫暐锛氫笂娓镐唬鐮佸敖閲忎笉鏀广€傛敼鍔ㄩ泦涓湪鏂板鏂囦欢涓?`cpp/CMakeLists.txt` 鐨?`HYBRID` 鍒嗘敮锛屽悎骞朵笂娓告椂鍐茬獊闈㈠皬銆?- 宸蹭慨鏀圭殑涓婃父鏂囦欢锛歚cpp/CMakeLists.txt`锛堟柊澧?`HYBRID` 鍚庣鍒嗘敮锛夈€乣README.md`锛堟湰鏂囦欢锛夈€?  鍏朵綑鍧囦负鏂板鏂囦欢銆?
## 杩愯搴撲笌瀹樻柟鏉ユ簮

鍒嗘瀯寤烘湡鍜岃繍琛屾湡涓や欢浜嬶紝鍒贩銆?
### 鏋勫缓鏈燂紙鏈粨搴撹剼鏈凡瑕嗙洊锛?
| 缁勪欢 | 鐢ㄩ€?| 璁稿彲 | 鏉ユ簮 |
| --- | --- | --- | --- |
| Android NDK r27c | 浜ゅ弶缂栬瘧 | 涓撴湁 | 鑷瀹夎 |
| Eigen 3.4.0 | Eigen锛堢函 CPU锛夊悗绔?| MPL2 | 鑷瀹夎 |

TFLite 涓?QNN 杩愯搴?*涓嶅湪鏋勫缓鏈熷紩鍏?*鈥斺€斿悗绔€氳繃 `dlopen` 鍦ㄨ繍琛屾湡鍔犺浇锛?CMake 閲屾病鏈?`LITERT_SDK_DIR` 鎴栦换浣?TFLite/LiteRT 澶存枃浠朵緷璧栥€?
> 鍘嗗彶涓婃湰浠撳簱鐢ㄨ繃 Google LiteRT锛坄libLiteRt.so` + dispatch 搴擄級锛屽悗宸插交搴曟媶闄わ細
> 涓€涓繘绋嬪彧鑳芥湁涓€涓?TFLite 杩愯鏃讹紝`libLiteRt.so` 鑷甫 207 涓叏灞€ `TfLite*`锛?> 涓庡師鐢?`libtensorflowlite.so` 鍚岃繘绋嬪繀 segfault锛坆ionic 涓嶆敮鎸?`RTLD_DEEPBIND` 闅旂锛夈€?> 璇﹁ `cpp/neuralnet/litertbackend.h` 椤堕儴娉ㄩ噴銆侺iteRT 鏈韩鏄?Apache-2.0锛?> 鍙粠 [`google-ai-edge/litert`](https://github.com/google-ai-edge/litert) 鐨?release 鍙栵紝
> 浣嗘湰浠撳簱涓嶅啀浣跨敤銆?
### 杩愯鏈燂紙涓嶈繘浠撳簱锛屽彂甯?release 鏃跺悎骞惰繘鏋勫缓浜х墿锛?
杩愯搴撳垎涓ょ被锛?*楂橀€氫笓鏈?*锛堣澶囬€氬父棰勮锛夊拰 **Google / 寮€婧?*锛堥渶鑷鑾峰彇閮ㄧ讲锛夈€?
**楂橀€氫笓鏈夊簱鈥斺€旀墜鏈轰笂閫氬父宸查瑁咃紝涓嶉渶瑕佷笅杞戒换浣曚笢瑗裤€?* 寮曟搸鍦ㄨ繍琛屾椂鎸?SoC 鑷姩鎸戝搴旂殑 Stub锛?
| 搴?| 浣滅敤 | 璁惧涓婄殑浣嶇疆 |
| --- | --- | --- |
| `libQnnHtp.so` | QNN HTP 鎬诲叆鍙ｏ紝杩愯鏃舵寜鐜鍔犺浇瀵瑰簲 Stub | `/vendor/lib64/` |
| `libQnnHtpV<NN>Stub.so` | 璇?SoC 鐨?HTP 浠ｇ悊搴擄紙CPU 渚э級 | `/vendor/lib64/` |
| `libQnnHtpV<NN>Skel.so` | 鍦?Hexagon 涓婃墽琛岀殑楠ㄦ灦搴?| `/vendor/lib/rfsa/adsp/` |
| `libQnnHtpPrepare.so` | 鍥惧噯澶囷紱鑻ュ凡鏈夋湁鏁堢紦瀛樺彲涓嶈 | `/vendor/lib64/` |
| `libSNPE.so` / `libSnpeHtpV<NN>Stub.so` / `libSnpeHtpV<NN>Skel.so` | SNPE 鍚庣锛坄.dlc`锛?| `/vendor/lib64/`銆乣/vendor/lib/rfsa/adsp/` |

**寮€婧愬簱鈥斺€擳FLite 鍚庣闇€瑕侊紝鎵嬫満涓嶉瑁咃紝蹇呴』鑷閮ㄧ讲銆?* 鏀惧湪寮曟搸鍚岀洰褰曟垨 `lib/` 瀛愮洰褰曪細

| 搴?| 浣滅敤 | 璁稿彲 | 鑾峰彇鏉ユ簮 |
| --- | --- | --- | --- |
| `libtensorflowlite.so` | TFLite 杩愯鏃讹紝`litertbackend.cpp` 鐢ㄥ畠寤鸿В閲婂櫒 | Apache-2.0 | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)锛屽彇瀵瑰簲鐗堟湰 AAR 閲岀殑 `jni/arm64-v8a/` |
| `libQnnTFLiteDelegate.so` | QNN 鐨?TFLite delegate锛屾寕鍒拌В閲婂櫒涓婅蛋 NPU | 楂橀€氫笓鏈夛紙闅?QAIRT 鍒嗗彂锛?| [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt)锛屼笌 QNN HTP 搴撳悓涓€濂?SDK |

鍏堟煡鑷繁鐨勮澶囪鍝釜 HTP 鐗堟湰锛?
```bash
adb shell getprop ro.soc.model      # 渚嬪 SM8550
adb shell ls /vendor/lib64/libQnnHtpV*.so
```

HTP 鐗堟湰涓?SoC 瀵瑰簲锛堟潵婧愶細楂橀€?QAIRT 鏂囨。銆乸ytorch/executorch `qc_schema.py`锛夛細

| HTP | 浠ｈ〃 SoC |
| --- | --- |
| v68 | SM8350锛堥獊榫?888锛夈€丼A8295銆丵CM6490銆丼C7280X / SC8280X |
| v69 | SM8450锛? Gen 1锛夈€丼M8475锛?+ Gen 1锛夈€丼M7450 |
| **v73** | **SM8550锛? Gen 2锛?*銆丼M8635銆丼C8380XP锛圶 Elite锛夈€丼A8255銆丵CS9100 |
| v75 | SM8650锛? Gen 3锛夈€丼A8620銆丼A7255 |
| v79 | SM8750锛? Elite锛?|
| v81 | SM8850锛? Elite Gen 5锛夈€丼A8797銆丼C8480XP锛圶2 Elite锛?|

鏈粨搴撶湡鏈洪獙璇佸湪 **SM8550 / HTP v73** 涓婂畬鎴愩€?
### 璁惧缂哄け鏃舵€庝箞琛?
| 瑕佷粈涔?| 瀹樻柟椤甸潰 |
| --- | --- |
| QNN 杩愯搴擄紙`libQnnHtp*.so`銆丼kel锛?| [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt) |
| `libQnnTFLiteDelegate.so`锛圦NN TFLite delegate锛?| 鍚屼笂锛孮AIRT SDK 鍐?|
| SNPE 杩愯搴擄紙`libSNPE.so`銆乣libSnpeHtp*.so`锛?| [Qualcomm Neural Processing SDK](https://www.qualcomm.com/developer/software/neural-processing-sdk-for-ai)锛堝凡骞跺叆 QAIRT锛?|
| `libtensorflowlite.so`锛圱FLite 杩愯鏃讹級 | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)锛屽彇 AAR 鍐?`jni/arm64-v8a/` |
| 瀹夎涓庣洰褰曠粨鏋?| [QAIRT 瀹夎鏂囨。](https://docs.qualcomm.com/doc/80-70033-15B/topic/qairt-install.html) |

娉ㄦ剰涓ょ偣锛歈AIRT 宸叉妸 SNPE 涓?QNN 鍚堝苟杩涘悓涓€涓?SDK锛堜笉鍐嶅崟鐙彂 SNPE 鍖咃級锛?SDK 瑕佹眰 **Ubuntu 22.04** 涓绘満锛學indows / macOS 闇€鍏堝湪铏氭嫙鏈洪噷璺戙€?
### 妯″瀷杞崲涓庨噺鍖栧伐鍏凤紙`.tflite` / `.dlc` 鐨勪骇鍑烘柟锛?
寮曟搸鍙杞崲濂界殑妯″瀷锛屼笉鍋氳浆鎹€備袱鏉¤矾绾跨殑浜у嚭宸ュ叿閮芥槸瀹樻柟鍏紑鐨勶紝**涓嶉渶瑕佷换浣曡处鍙?*锛?
| 浜х墿 | 宸ュ叿 | 璁稿彲 | 骞冲彴 | 鑾峰彇 |
| --- | --- | --- | --- | --- |
| `.tflite`锛坕nt8锛?| **AI Edge Quantizer**锛堟棫鍚嶏紝瀹樻柟宸叉敼鍚?**LiteRT Quantizer**锛?| Apache-2.0 | Linux / Windows / macOS | `pip install ai-edge-quantizer`锛屾垨 [`google-ai-edge/ai-edge-quantizer`](https://github.com/google-ai-edge/ai-edge-quantizer) |
| `.dlc`锛坒loat32锛?| QAIRT 鐨?`snpe-tflite-to-dlc` | 楂橀€氫笓鏈?| 浠?Linux x86_64 | 瑙佷笅鏂圭洿閾?|
| `.dlc`锛坕nt8锛?| QAIRT 鐨?`snpe-dlc-quantize`锛堜笂涓€姝ヤ骇鍑?float dlc 鍚庡啀閲忓寲锛?| 楂橀€氫笓鏈?| 浠?Linux x86_64 | 鍚屼笂 |

QAIRT 鐩撮摼锛圦ualcomm 瀹樻柟 softwarecenter锛?*鍖垮悕鍙笅**锛屽凡楠岃瘉杩斿洖 `PK\x03\x04`锛夛細

```
https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.47.0.260601/v2.47.0.260601.zip
```

鐢?`scripts/fetch-quant-tools.sh` 涓€骞舵媺鍙栥€傞厤濂楄繕鏈夊畼鏂?[AIMET](https://github.com/quic/aimet)锛堥噺鍖栨劅鐭ヨ缁冿級涓?[QIDK](https://github.com/qualcomm/qidk)锛堢ず渚嬶紝鍚妸 SDK 鎵撴垚闀滃儚鐨?`qairt_docker`锛夈€?
涓夋潯纭害鏉燂細

1. **鐗堟湰蹇呴』瀵归綈**銆俙.tflite` 鐨?flatbuffer 閲岀儳鐫€缂栬瘧鏃剁殑 SDK 鐗堟湰锛坄Context binary SDK version: 2.47.0`锛夛紝
   杩愯鏈?TFLite 涓?QNN 涓荤増鏈笉涓€鑷翠細鍛婅鐢氳嚦缂栬瘧澶辫触銆傛崲 QAIRT 澶х増鏈墠鍏堢‘璁ゆā鍨嬬殑鐗堟湰鍙枫€?2. **骞冲彴**銆俀AIRT 杞崲鍣ㄥ彧鏈?Linux x86_64锛學indows 闇€ WSL/铏氭嫙鏈猴紱AI Edge Quantizer 鏄函 Python锛屽悇骞冲彴閫氱敤銆?3. **椤哄簭**銆俙snpe-tflite-to-dlc` 涓嶅悆閲忓寲杩囩殑 `.tflite`锛岃緭鍏ュ繀椤绘槸 float32 鐨?tflite 鎴?onnx锛?   鎵€浠?`.dlc` 璺嚎鐨勯摼鏉℃槸 `onnx/float32 tflite 鈫?.dlc 鈫?snpe-dlc-quantize`銆?
### 瀹樻柟鏉冮噸 鈫?`.tflite` 鐨勫畬鏁撮摼鏉★紙宸茶窇閫氾級

鍥涙锛岄櫎鏉冮噸澶栧叏鏄畼鏂瑰叕寮€宸ュ叿锛屾棤闇€璐﹀彿锛?
```bash
# 1. 鏉冮噸锛歬atagotraining.org 鐩撮摼锛屽尶鍚嶅彲涓嬶紙HEAD 浼?302锛岀洿鎺?GET锛?curl -L -o m.bin.gz https://media.katagotraining.org/uploaded/networks/models/kata1/<name>.bin.gz
#    鏋舵瀯娓呭崟涓庡悇灏哄鏈€鏂版潈閲嶏細https://katagotraining.org/networks/

# 2. .bin.gz 鈫?ONNX锛?-model 涔熷彲鐩存帴鍚?.bin.gz 鐨勫悓涓€濂楀弬鏁帮級
#    -skip-scale8 蹇呭姞锛岃涓嬫柟銆宻cale8 闄烽槺銆?katago dumponnx -model m.bin.gz -out m.onnx -nn-x-len 19 -nn-y-len 19 -skip-scale8

# 3. ONNX 鈫?float32 TFLite銆備袱娈靛紡锛屼笉鑳戒竴姝ュ埌浣嶏細
#    (a) onnx2tf 浜у嚭鐨勬槸 saved_model锛?o 鏄洰褰曚笉鏄枃浠讹級
python -m onnx2tf -i m.onnx -o sm/
#    (b) 鍐嶇敤 TF 鐨勮浆鎹㈠櫒鍑?.tflite锛屼笖蹇呴』 experimental_new_converter=True
#        鈥斺€?榛樿锛堥潪 MLIR锛夎矾寰勪骇鍑虹殑 conv 鏉冮噸甯冨眬鏄弽鐨勶紝TFLite 鎸?#        [out,in,kh,kw] 璇绘垚 [out,kh,kw,in]锛孭repare 鏃舵姤
#          conv.cc: input_channel % filter_input_channel != 0 (1 != 0)
#        杩欎釜閿欏湪 onnx2tf 鍜?TF 鍐呯疆閲忓寲涓ゆ潯璺笂閮藉嚭鐜拌繃锛孧LIR 璺緞娌℃湁銆?python - <<'EOF'
import tensorflow as tf
c = tf.lite.TFLiteConverter.from_saved_model("sm")
c.experimental_new_converter = True          # MLIR锛屽繀椤?c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
open("m_f32.tflite", "wb").write(c.convert())
EOF

# 4+5. int8 閲忓寲 + 璁惧鍙鍖栥€備竴涓剼鏈悶瀹氾紙瑙?scripts/quantize_tflite.py锛夛細
python scripts/quantize_tflite.py m_f32.tflite m_int8.tflite
```

杩欎竴姝ラ粯璁ょ敤**鍚堟垚鏍″噯鏁版嵁**锛堝鐢ㄦ潵鏀舵暃 min/max 鍖洪棿锛夈€傝绮惧害灏辩敤鐪熷疄灞€闈細
寮曟搸甯?`KATAGO_DUMP_INPUTS=<dir>` 璺戝嚑鎵嬫浼氭妸鍠傜粰妯″瀷鐨勮緭鍏ュ師鏍疯浆鍌紝鍐嶇敤
`scripts/make_calibration.py` 鍒囨垚鏍″噯/鐣欏嚭娴嬭瘯涓ゅ锛宍--rep-dir` 鎸囪繃鍘诲嵆鍙細

```bash
KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model m.bin.gz -config gtp.cfg
adb pull /data/local/tmp/cal ./cal
python scripts/make_calibration.py --dump ./cal --out ./calib --holdout 12
python scripts/quantize_tflite.py m_f32.tflite m_int8.tflite --rep-dir ./calib
```

锛堟敞鎰?tflite 渚?*绾湡瀹炲眬闈?*鏍″噯鍙兘浜х敓 scale鈮?e-12 鐨勭梾鎬佸紶閲忓鑷?delegate
宕╂簝锛岄渶瑕佹幒灏戦噺鍚堟垚鏍锋湰鍏滃簳鈥斺€旇瑙併€岀湡瀹炲眬闈㈡牎鍑嗐€嶄竴鑺傜殑鏁欒 3銆傦級

**閲忓寲瀹岀珛鍒婚獙璇?*锛坄scripts/verify_int8.py`锛岄殢浠撳簱鎻愪緵锛涘畠鍚屾椂璇佹槑鏂囦欢鑳藉姞杞解€斺€?aeq 澶栭儴缂撳啿閭ｄ釜 bug 鍦?PC 涓婅兘璺戙€佸彧鏈夋墜鏈轰笂鐐革級锛?
```bash
python scripts/verify_int8.py m_f32.tflite m_int8.tflite
# 棰勬湡锛歩nt8 RUN OK + corr鈮?.993锛堥潪瀵圭О婵€娲伙級
# 鍚屼竴鑴氭湰瀹炴祴鐨勪袱涓敋鐐癸細瀵圭О婵€娲?corr 0.99040 / 闈炲绉?corr 0.99333
```

**鏈€鍚庝竴姝ワ細鐢熸垚瀛樻牴 sidecar锛堟病鏈夊畠寮曟搸涓嶄細璧板姞閫熻矾寰勶級**锛坄scripts/make_stub.py`锛夛細

```bash
python scripts/make_stub.py m.bin.gz m_int8.bin.gz    # 瀹樻柟瀹屾暣鏉冮噸 鈫?涓?m_int8.tflite 閰嶅鐨勫瓨鏍?```

涓轰粈涔堝繀椤绘湁杩欎竴姝ワ細寮曟搸鎸?`.bin.gz` 鏄湡鏉冮噸杩樻槸瀛樻牴"鍒嗘淳鈥斺€?*鐪熸潈閲嶄紭鍏堣蛋 Eigen CPU**
锛坄hybridbackend.cpp`锛寁1.18.2 璧风湡鏉冮噸鍘嬭繃鍏勫紵鍔犻€熸枃浠讹級锛屾墍浠?*涓嶈兘**鎶婂畼鏂?83MB 鐨?瀹屾暣鏂囦欢鐩存帴褰?`-model` 浼犮€傚姞閫熻矾寰勶紙`.tflite`/`.dlc`锛夎鐨勬槸瀛樻牴锛?*鎻忚堪绗?+ 澶存潈閲嶏紝
涓诲共鍓ユ帀**锛堜富骞叉湰浣撳氨鍦?`.tflite` 閲岋級銆傞噺鍖栧彧鏀?`.tflite`锛屽瓨鏍逛粠澶村埌灏句笉琚銆?
鏂囦欢鏍煎紡锛坄desc.cpp` / `nnhead.cpp`锛実zip 鍐呮槸"鏂囨湰琛?+ 浜岃繘鍒舵诞鐐瑰潡"浜ゆ浛锛夛細

```
<澶?        name / version / in閫氶亾 / global閫氶亾 / "trunk" / 鍧楁暟 / 5 涓富骞茬淮搴?conv1...    涓诲共鍗风Н鍧楋紙~93MB 澶уご锛屽墺鎺夌殑灏辨槸杩欐锛?ginputw     鍏ㄥ眬杈撳叆鏉冮噸 + trunk/norm锛圕PU 琛ョ畻澶磋鐢ㄧ殑涓诲共褰掍竴鍖栫粺璁★紝淇濈暀锛?trunk/actv / policyhead / valuehead   澶存潈閲嶏紙淇濈暀锛屼竴鐩村埌鏂囦欢灏撅級
```

宸ュ叿浜у嚭 = **閲嶅啓鐗堟湰鍙蜂负 10008 鐨勫ご + 瀹樻柟鐨?ginputw 鍧?+ 瀹樻柟 `trunk/norm` 璧峰埌鏂囦欢灏?*銆?**楠屾敹鏂瑰紡**锛氬瀹樻柟 `kata1-b20c256x2-s5303129600-d1228401921.bin.gz` 鐢熸垚鐨勫瓨鏍癸紝
瑙ｅ帇鍚庝笌 BadukAI 鍑哄巶鐨?`20b.bin.gz` **閫愬瓧鑺備竴鑷?*锛坢d5 `d5b9dc21...`锛?69061 B锛夈€?锛堟敞鎰?`@BIN@` 鏍囪鍚?*涓嶈窡鎹㈣**銆乫loats 鍧椾互 `\n` 缁撳熬鈥斺€斿繀椤绘寜瀛楄妭鍖归厤锛屾寜琛岃浼氭妸
浜岃繘鍒跺綋鏂囨湰锛宍nnhead.cpp:30` 鐨勬敞閲婁笓闂ㄥ己璋冧簡杩欑偣銆傦級

**绗?4 姝ョ殑鍏釜鍧戯紙`scripts/quantize_tflite.py` 宸插叏閮ㄥ鐞嗭紝鑷繁鍐欐椂閫愭潯瀵癸級**锛?
1. **`ai-edge-quantizer` 娌℃湁 CLI**锛宍python -m ai_edge_quantizer` 鐩存帴
   `No module named ai_edge_quantizer.__main__`銆傚彧鑳界敤 Python API
   锛坄Quantizer` + `RecipeManager.add_quantization_config`锛夈€?
2. **蹇呴』缁?recipe 鍔?`skip_checks=True`**锛屽惁鍒欓粯璁ょ瓥鐣ョ殑绮剧‘閰嶇疆鍖归厤浼氭嫆缁?   锛坄ValueError: ... was not found in the policy`锛夈€傚彟澶?`algorithm_key` 瑕佺敤
   `AlgorithmName.MIN_MAX_UNIFORM_QUANT.value` 鏋氫妇鍊硷紝浼犲瓧绗︿覆 `'SRQ'`/`'MIN_MAX_UNIFORM_QUANT'`
   閮戒細 `not a valid AlgorithmName`銆?
3. **妯″瀷蹇呴』鏈?SignatureDef**锛宍calibrate()` 闈?signature key 瀹氫綅瀛愬浘銆俙onnx2tf` 鐨?   `-osd` 鍦ㄨ繖涓増鏈笉鐢熸晥锛堜骇鍑轰粛鏄?`{}`锛夛紱璧颁笂闈?(b) 鐨?TF 杞崲鍣ㄤ細鑷姩甯︿笂
   `serving_default`銆傝嫢鎵嬩笂鐨勬ā鍨嬫病鏈夛紙姣斿鍘熺増閭ｄ唤 `20b.tflite`锛夛紝瑕佸厛鐢?   `SignatureDefT`/`TensorMapT` 鎵嬪伐琛ヤ竴涓啀閲忓寲銆傛牎鍑嗚繕寰楁妸 XNNPack 鍏虫帀
   锛坈alibrator 纭紪鐮?`use_xnnpack=True`锛岃€?XNNPack 澶勭悊涓嶄簡杩欏紶鍥剧殑鍔ㄦ€?batch锛夈€?
4. **銆愭渶鍏抽敭銆戦噺鍖栧畬鐨勬枃浠惰澶囦笂璺戜笉璧锋潵**锛?   ```
   ERROR: Input tensor 88 lacks data
   Uncaught exception: TFLite: TfLiteInterpreterInvoke 澶辫触
   ```
   aeq锛坄ai_edge_litert` schema锛夋妸澶ф潈閲嶇殑 `Buffer` **鍐欏埌浜?flatbuffer 澶栭潰**鈥斺€?   `field0=data` 缂哄け锛屾敼鐢?`field1=offset(u64)` + `field2=size(u64)` 鎸囧悜鏂囦欢鏈熬
   锛坆uffer 86 瀹炴祴 `offset=23848144, size=4864`锛宍23848144+4864=23897008 鈮?鏂囦欢闀縛锛夈€?   鑰?*璁惧涓婄殑 TFLite 2.16.1 鏄€?schema锛坄field0=data, field1=size(u32)`锛夛紝鍙 field0**锛?   璇诲埌绌?鈫?姣忎釜 conv 鏉冮噸閮藉姞杞戒笉鍒般€?   **淇硶**锛氳鍥炴ā鍨嬶紝鎶?`offset/size` 鎸囩殑瀛楄妭鎼繘 `b.data`锛屾竻闆?`offset/size`锛?   鍐?`write_model`銆傞獙璇佹柟娉曟槸鍘熷瀛楄妭瑙ｆ瀽璇?buffer 鐨?vtable鈥斺€?   鍧忕殑褰㈠ `slots=[0,12,4]`锛坉ata 缂哄け锛夛紝濂界殑鏄?`slots=[4]`锛坉ata 鍦?field0锛夈€?   杩欎竴姝?`quantize_tflite.py` 浼氳嚜鍔ㄥ仛锛?*鏀瑰畬涓嶉獙璇佺瓑浜庢病鏀?*銆?
5. **閲忓寲鑼冨洿鐩存帴鍐冲畾 invoke 蹇參锛屽埆鍙噺 CONV**锛坄quantize_tflite.py` 鐨?recipe 宸茶鐩栧叏绠楀瓙锛夈€?   鍙噺鍖?`CONV_2D/FC` 鏃讹紝`ADD/MUL/CONCAT` 鐣欏湪 float32銆佹瘡涓竟鐣屾彃涓€瀵?Q/DQ鈥斺€?   20b 涓诲共涓婂鍑虹害 95 涓妭鐐广€傚悓鏈哄疄娴嬶細

   | recipe | invoke | 绮惧害锛堜富骞茶緭鍑?vs float32 婧愶級 |
   | --- | --- | --- |
   | 涓嶉噺鍖栵紙float32锛?| 2.64 ms | 鈥?|
   | 鍙噺 CONV | 2.23 ms | corr **0.99691**锛宮ean_abs 0.078 |
   | **鍏ㄧ畻瀛?* | **1.41 ms** | corr **0.99040**锛宮ean_abs 0.137 |
   | 鍏ㄧ畻瀛?+ `htp_use_fold_relu=1`锛堝紩鎿庡凡榛樿锛?| **1.35 ms** | 鍚屼笂 |
   | 鍏ㄧ畻瀛?+ 婵€娲婚潪瀵圭О锛坄symmetric: False`锛岃绗?6 鍧戯級 | **0.95 ms** | corr **0.99333**锛宮ean_abs 0.114 |
   | 鍙傝€冩ā鍨嬶紙鍏?int8锛?| 0.88 ms | 鈥?|

   **鍏ㄧ畻瀛愬揩 1.58 鍊嶏紝浠ｄ环鏄?corr 鎺?0.006銆?* 鍙傝€冩ā鍨嬫湰韬氨鏄叏 int8锛屾墍浠ヨ繖涓噺绾?   搴旇鍙帴鍙楋紱瑕佹洿鍑嗗氨鐢?`--rep-dir` 鍠傜湡瀹炲眬闈紙鑴氭湰榛樿鍙敤 24 涓悎鎴愭牱鏈級銆?
   渚嬪锛?*`SQRT/DIV/SUM/MEAN` 蹇呴』鐣欏湪 float**锛孴FLite 鐨?SQRT 鍐呮牳娌℃湁 int8 璺緞锛?   寮鸿閲忓寲浼氬湪 `Prepare` 闃舵鎶?`Node number 2 (SQRT) failed to prepare`銆?   杩欏嚑涓槸鏍囬噺褰掔害锛屽弬鑰冩ā鍨嬫湰鏉ヤ篃鏄湪鍥惧绠楃殑锛岀暀 float 鍙鍑犲 Q/DQ銆?
6. **銆愬崟椤规彁閫熸渶澶氾紝0.40 ms銆戞縺娲诲繀椤诲啓 `"symmetric": False`锛堥潪瀵圭О锛?*锛?   `activation_tensor_config` 涓嶅啓 `symmetric` 瀛楁鏃?aeq 榛樿**瀵圭О**鏂规锛?   鎵€鏈夊嵎绉緭鍏?杈撳嚭 `zp=0`銆俁eLU 鍚庣殑婵€娲绘槸闈炶礋鏁版嵁锛屽绉伴噺鍖栨氮璐逛竴鍗婇噺绋?   锛堢簿搴︼級锛屾洿瑕佸懡鐨勬槸 **zp=0 浼氳 QNN/HTP 璧板彟涓€鏉℃洿鎱㈢殑 int8 鍗风Н鍐呮牳**銆?   鍚屼竴妯″瀷鍙敼杩欎竴琛岋細

   | 婵€娲绘柟妗?| 鍗风Н杈撳叆 zp | invoke | 绮惧害 corr |
   | --- | --- | --- | --- |
   | 瀵圭О锛坅eq 榛樿锛?| 0 | 1.35 ms | 0.99040 |
   | **闈炲绉帮紙`symmetric: False`锛?* | 鈭?28 | **0.95 ms** | **0.99333** 鈫?|

   锛坈orr 鐢?`scripts/verify_int8.py` 瀹炴祴锛屼笌鏁欑▼閲岀殑楠岃瘉鍛戒护鍚屼竴濂楄緭鍏ャ€傦級

   鏉冮噸淇濇寔 `symmetric: True`锛圱FLite 鍙屾柟绾﹀畾锛氭潈閲嶅绉般€佹縺娲婚潪瀵圭О锛夈€?   **楠屾敹鍒ゆ嵁**锛氶噺鍖栧悗 dump 鍗风Н杈撳叆鐨?`zeroPoint`锛屽簲涓庡弬鑰冩ā鍨嬩竴鑷存槸 **鈭?28**
   鑰屼笉鏄?0銆傝繖鏉′篃鏄?涓轰粈涔堟墍鏈夌粨鏋勫亣璁撅紙鑺傜偣鏁?娴侀噺/鍒犵┖绠楀瓙/鎸?relu/QNN 鍙傛暟锛?   鍏ㄩ儴鎵戠┖"鐨勭瓟妗堚€斺€攆32/fp16 娌℃湁 zeroPoint 姒傚康锛屽彧鏈?int8 鎵嶈俯杩欎釜鍧戯紝
   鎴愭湰鍦?*鍐呮牳閫夋嫨**鑰屼笉鍦ㄥ浘缁撴瀯銆?
**`dumponnx` 鐨勪袱绉嶈幏鍙?*锛?
- 涓婃父 release 鐩存帴涓嬶紝閫夊甫 **ONNX 鍚庣**鐨勫寘锛坄USE_ONNX_BACKEND` 鎵嶇紪浜嗗鍑哄櫒锛夛細
  `katago-v1.18.1-onnx-openvino2026.2.1-windows-x64.zip`銆乣katago-v1.18.1-onnx1.24.4-directml-windows-x64.zip`銆?  **v1.18.2 璧峰彧鍙?CUDA 鍖咃紝娌℃湁 ONNX 鍚庣** 鈥斺€?鎹㈢増鏈墠鍏?`gh release view <tag>` 鐪嬭祫浜у悕銆?  娉ㄦ剰 CUDA 鍖?*涓嶈兘**鏇夸唬锛歚USE_CUDA_BACKEND` 涓嶆弧瓒?`dumponnx` 鐨勭紪璇戝畧鍗€?- 鑷繁缂栵紙涓嶆兂瑕?ONNX Runtime 鏃讹級锛歚-DUSE_ONNX_EXPORT=ON -DONNX_EXPORT_PROTOBUF_ROOT=<protobuf 鍓嶇紑>`銆?  鍙紪瀵煎嚭鍣ㄣ€佷笉缂栨墽琛屽悗绔紝浣嗚 protobuf 鈮?.21锛坄protoc` + `libprotobuf`锛夊拰 zlib銆?  MSVC 涓嬪彟闇€ `/utf-8`锛堝凡鍔犺繘 CMake锛夛紝鍚﹀垯涓枃娉ㄩ噴琚寜 GBK 瑙ｇ爜浼氱偢鍑轰竴涓插亣璇硶閿欒銆?
Python 渚濊禆锛堢 3銆? 姝ワ級锛歚tensorflow` `tf-keras` `onnx` `onnx2tf` `ai-edge-quantizer`銆?`onnx2tf` 缂?`tf_keras` 浼氱洿鎺?`ModuleNotFoundError`锛岃 `tf-keras`銆?
**宸查獙璇佺増鏈?*锛?026-11锛學indows 瀹炴祴璺戦€氾紱aeq 瀹樻柟宸叉敼鍚嶅純鐢ㄣ€丄PI 浼氭紓锛?鎹㈢増鏈悗**蹇呴』**鎸夌 6 鍧戠殑鍒ゆ嵁鍥炲綊鈥斺€旈噺鍖栧畬 dump 鍗风Н杈撳叆 `zeroPoint` 搴斾负 鈭?28锛夛細

```
ai-edge-quantizer 0.10.1    ai-edge-litert 2.3.0
tensorflow 2.21.0           onnx2tf 1.28.8
onnx 1.23.2                 numpy 2.4.6        flatbuffers 25.12.19
```

**`--rep-dir` 鐨勭湡瀹炴爣瀹氭暟鎹€庝箞鏉?*锛氬紩鎿庢湁 `KATAGO_INPUT_DUMP=<path>` 鐜鍙橀噺锛?璺戜竴灞€/涓€娆″熀鍑嗗悗钀界洏鐨勬槸 `int[3] 澶?symmetric, nSpatial, nGlobal) + spatial floats
+ global floats` 鐨勮８浜岃繘鍒讹紝**涓嶆槸 npy**鈥斺€旇鑷繁鎸夊浘杈撳叆鍚嶅垏鎴?`.npy` 鏀捐繘鐩綍
锛坄InputSpatial` 閲嶆帓鎴?`[1,19,19,22]`銆乣InputGlobal` `[1,19]`锛宍InputMask` =
spatial 绗?0 閫氶亾锛涜剼鏈寜杈撳叆鍚嶅ぇ灏忓啓涓嶆晱鎰熷瓙涓插尮閰?`.npy`锛夈€傞粯璁ょ殑 24 涓悎鎴?鏍锋湰宸插 corr 0.994锛屽彧鍦ㄨ姒ㄦ渶鍚庝竴鐐圭簿搴︽椂鎵嶉渶瑕佽蛋杩欐潯璺€?
**scale8 闄烽槺锛堟媶鍒嗗紡閾捐矾蹇呭姞 `-skip-scale8`锛屽惁鍒欏樊 8 鍊嶏級**锛?
`dumponnx` 榛樿璋?`applyScale8ToReduceActivations()`锛坄desc.cpp:355`锛夛紝鎶婃暣缃戦噸鍙傛暟鍖栨垚
銆屾縺娲幻?銆嶇殑绛変环褰㈠紡渚?CUDA 鍐呮牳鐢紱`eigenbackend` **涓嶈皟瀹?*锛宍nnhead` 鍙堜粠 `.bin.gz` 璇?**鏈彉鎹?*鐨勫ご鏉冮噸銆備袱杈瑰昂搴︿笉涓€鑷?鈫?涓诲共梅8銆佸ご涓嶅彉銆?
| 鍒ゆ嵁 | 鍔犱簡 `-skip-scale8` | 娌″姞 |
| --- | --- | --- |
| 涓诲共杈撳嚭鑼冨洿 | `-32.2 .. 25.7` | `-4.0 .. 3.2`锛堟濂?梅8锛?|
| 杩?`bnRelu` 鍚?vs Eigen | **cos=1.000000** maxdiff=0.0001 | cos=0.967 maxdiff=20.6 |

璋冪敤鐐瑰彧鏈?`dumponnx.cpp:123` 鍜?`cudaandrocmbackend.inc:4653`锛沗-skip-scale8` 鏃舵棩蹇椾細鎵?`scale8Applied=false`锛?*鐪嬪埌 `true` 灏辨槸閿欑殑**銆傝浆鎹㈠墠鍏堢敤杩欐潯鍒ゆ嵁鑷锛屽埆绛夎窇瀹屾鎵嶅彂鐜般€?
### SNPE 鍚庣锛氳繍琛屽簱涓庡凡楠岃瘉鐨勮皟鐢ㄥ簭鍒?
**杩愯搴撴湁涓や唤锛屽樊鍒緢澶?*锛?
| 鏉ユ簮 | 澶у皬 | 瀹炴祴 |
| --- | --- | --- |
| 璁惧 `/vendor/lib64/libSNPE.so` | 11 MB锛堢簿绠€鐗堬級 | `Snpe_DlContainer_Open` **娈甸敊璇?* 鉁?|
| 楂橀€?SNPE SDK 鑷甫 `libSNPE.so` | 27.5 MB锛堝畬鏁寸増锛?| 姝ｅ父锛?1/32 绗﹀彿 鉁?|

寮曟搸鎸夎８鍚?`dlopen("libSNPE.so")`锛屾墍浠ヨ皝鍦ㄥ墠鍙栧喅浜?`LD_LIBRARY_PATH`銆?**蹇呴』璁╁畬鏁寸増鍦ㄥ墠**锛屽惁鍒欎竴璋?`DlContainer_Open` 灏卞穿銆?
**璋冪敤绾﹀畾宸茬敤鎺㈤拡楠岃瘉**锛坄Snpe_Util_IsRuntimeAvailable` 杩斿洖
`cpu=yes gpu=yes dsp=yes aip=no`锛夆€斺€?杩欎竴鏉″悓鏃惰瘉鏄庝簡鏋氫妇鍊硷紙`kRuntimeDsp = 3`锛?鍜屽嚱鏁扮鍚嶉兘鏄鐨勶紝鍥犱负绛惧悕閿欎簡浼氱洿鎺ュ穿鎴栬鍒板瀮鍦俱€傛帰閽堝湪 `D:/DS/_tensors/snpe_probe.cpp`銆?
**鍙敤鐨勮皟鐢ㄥ簭鍒?*锛堥€愭璺戦€氾級锛?
```
DlContainer_Open(dlc) -> SNPEBuilder_Create -> RuntimeList(dsp,gpu,cpu)
-> SNPEBuilder_SetRuntimeProcessorOrder -> SetPerformanceProfile -> Build
-> SNPE_SNPE_GetInput/OutputTensorNames -> SNPE_ExecuteUserBuffers
```

鐢ㄦ埛缂撳啿璧?**閲忓寲 UserBufferMap**锛坄UserBufferMap_Create` 鈫?`Util_CreateUserBuffer` 鈫?`UserBufferMap_Add`锛夛紝杈撳叆渚ф寜姣忓眰鐨?TF-N 缂栫爜锛坄TfN_GetMin` / `GetQuantizedStepSize`锛?鍋?float鈫掑畾鐐硅浆鎹紝杈撳嚭渚у弽鍚戣繕鍘熴€傝繖涓庡弽姹囩紪 `0x11ac24鈥?x11ade0` 鐨勮皟鐢ㄥ簭鍒椾竴鑷淬€?锛堟鍓嶆帰閽堥樁娈佃鍒?璇ュ簱娌℃湁 `Snpe_UserBufferMap_*`"锛屽疄闄?`llvm-nm -D libSNPE.so` 宸茬‘璁ゅ叏閮ㄥ鍑猴紝宸叉洿姝ｃ€傦級

**杩欎唤搴撶己鐨勭鍙?*锛歚Snpe_SNPEBuilder_Save`锛堢紦瀛樿惤鐩樿繖鏉¤矾璧颁笉閫氾紝涓嶅奖鍝嶆帹鐞嗭級銆?`Snpe_SNPEBuilder_ValidateCache` 鍙湪瀹屾暣鐗堥噷鏈夈€?
**宸叉墦閫氾細`.dlc` 鍙 SNPE 姝ｅ父鍔犺浇锛屼笖鎺ㄧ悊璧?DSP銆?*

`.dlc` 鏂囦欢鏈韩**涓嶆槸** zip/gzip 绛夊綊妗ｏ紙澶撮儴鏄?`axgoJupdj905cbks...`锛屾棤 `PK` 榄旂爜锛?鍐呭楂樼喌锛夛紝浣?*瀹冪‘瀹炴槸鍚堟硶鐨?SNPE 瀹瑰櫒**鈥斺€斾箣鍓?`DlContainer_Open` 杩斿洖 NULL 鐨勬牴鍥?**涓嶆槸鏂囦欢鏍煎紡锛岃€屾槸缂哄皯 DSP 杩愯鐜**銆係NPE 鎵撳紑瀹瑰櫒闇€瑕佷笌 Hexagon DSP 渚?skel 搴?鎻℃墜锛岀幆澧冧笉鍏ㄥ氨澶辫触銆?
**鍏抽敭锛氬繀椤诲甫 `hexagon` 鐩綍鐨?DSP 鐜**锛圓pp 鐨?`hexagon/` 閲屾槸鍚勭増鏈?`libSnpeHtpV<NN>Skel.so`銆乣libQnnHtpV<NN>Skel.so`锛夛細

```sh
export LD_LIBRARY_PATH="<lib_dir>:<hexagon_dir>:/vendor/lib64:/system/vendor/lib64"
export ADSP_LIBRARY_PATH="<lib_dir>;<hexagon_dir>;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
```

**瀹炴祴璇佹嵁锛堝皬绫?13 Pro / SM8550 / Hexagon v73锛?*锛?
- 寮曟搸鍚姩鍗虫墦鍗?`use SNPE on DSP`锛汥SP 渚у姞杞?`libSnpeHtpV73Skel.so`锛坄snpe_2_51_0`锛夈€?- `strace` 鎶撳埌寮曟搸**鐪熺殑鎵撳紑浜嗗悓鍚?`.dlc`**锛?  `openat(AT_FDCWD, ".../kata1-tf3-b11c768-s12002M-d6304M.dlc", O_RDONLY) = 4`
- 妯″瀷鍔犺浇鎴愬姛锛歚Loaded model .../kata1-tf3-b11c768-s12002M-d6304M.bin.gz`锛?  `Model name: kata1-tf3-b11c768-s12002M-d6304M`銆?- `genmove_analyze b` 杩斿洖瀹屾暣鍒嗘瀽锛坴isits / winrate / utility / PV锛夛紝`play D17`銆?
**鍚姩鏂瑰紡**锛堜笌 App 涓€鑷达紝`libkatago.so` 鐩存帴褰撳彲鎵ц鏂囦欢璺戯級锛?
```sh
libkatago.so gtp -model <stub.bin.gz> -config <gtp.cfg>
```

`.bin.gz` 鏄?*鍏冩暟鎹瓨鏍?*锛堣В鍘嬪悗绾?109 瀛楄妭锛屽惈妯″瀷鍚嶄笌 `40017 / 22 / 19 / 2 / 3 / 6 / 1`锛夛紝
寮曟搸璇诲畠鍚庢寜**鍚屽悕**鍘绘壘 `.dlc` 鏈綋鈥斺€斾袱鑰呭繀椤婚厤濂椼€佸悓鐩綍鍚屽悕銆?
> 娉細浠ヤ笂楠岃瘉鐢ㄧ殑鏄弬鑰冨紩鎿庯紙App 鍐?`libkatago.so`锛宮d5 `15c7f32d...`锛夈€?
### 鑷骇 `.dlc` 涓庢湰浠撳簱 SNPE 鍚庣锛堥樁娈?3锛岀鍒扮宸茶窇閫氾級

**鑷骇 dlc 鐨勮浆鎹㈤摼**锛坄qairt-converter` 鏄?Python 鑴氭湰锛宍PYTHONPATH=<sdk>/lib/python`锛夛細

```bash
# 1. 鍘绘帀杈撳嚭绔殑 Identity锛? 涓函閫忎紶鑺傜偣锛沷pset20 涓?qairt-converter 鎶?#    "Identity: unsupported version"锛岃€屽甫 ReduceSum 鐨勫畬鏁存ā鍨嬩笉鑳介檷 opset鈥斺€?#    ReduceSum 瑕?鈮?3銆丮axPool 鍙敞鍐屽埌 12锛屼袱杈瑰啿绐侊紝鎵€浠ュ彧鍒犺妭鐐逛笉鏀圭増鏈級
# 2. 涓変釜杈撳叆閮芥湁鍔ㄦ€?batch 缁达紝蹇呴』鐢?-s 閫愪釜缁欐锛屽惁鍒欐姤
#    "Missing command line inputs for dynamic inputs"
qairt-converter -i 20b_full_noid.onnx -o 20b_full.dlc \
    -s InputSpatial 1,22,19,19 -s InputGlobal 1,19,1,1 -s InputMask 1,1,19,19
# 浜х墿 89.8MB锛孼IP 鏈姞瀵嗭紙鍙傝€?App 鐨?dlc 鏄?XOR 鍔犲瘑鐨勶紝鎴戜滑涓嶅啀瑙ｅ瘑鈥斺€?# 寮曟搸閬囧埌闈?ZIP 澶翠細鐩存帴鎶?杩欐槸鍒鐨勫姞瀵?dlc"锛?```

**閰嶅瀛樻牴鏄?8 瀛楁绾厓鏁版嵁**锛堜笌鎷嗗垎寮?`.tflite` 鐨勫瓨鏍逛笉鍚岋紝SNPE 璺緞涓嶉渶瑕佸ご鏉冮噸锛夛細

```
name / version / inCh / globCh / valueCh / scoreCh / policyCh / ownershipCh
g170-b20c256x2-s5303129600-d1228401921
40017 / 22 / 19 / 3 / 4 / 1 / 1
```

**鏈粨搴?snpebackend 鐨勪慨姝ｆ竻鍗?*锛堝叏閮ㄥ鐓?QAIRT SDK 鐨?`include/SNPE` 澶撮€愪釜鏍歌繃锛夛細

| 闂 | 淇 |
| --- | --- |
| `kRuntimeDsp=3` 鏄敊鐨?| A/B 瀹炴祴锛? 鈫?SNPE 鐩爣 `GPU16_A740`锛圙PU fp16锛夛紝**2 鎵嶆槸 DSP**锛堢洰鏍囧彉 `HTP_V73_SM8550_8MB`锛?|
| `GetInputTensorNames` 缁戞垚鍑哄弬 | 鍘熷瀷鏄?*鐩存帴杩斿洖 StringList**锛岃鏁扮敤 `StringListSize` |
| `GetInputOutputBufferAttributes` 缁戞垚鏁扮粍鍑哄弬 | 鍘熷瀷鏄?*鎸夊紶閲忓悕鍙栧崟涓?attrs** |
| `ExecuteUserBuffers` 澶氫簡 batch 鍙傛暟 | 鍘熷瀷 3 鍙傘€乣Snpe_ErrorCode_t` 杩斿洖锛?=鎴愬姛锛屾寜 bool 璇讳細鎶婃垚鍔熷綋澶辫触锛?|
| `UtilCreateUserBuffer` 鍙傛暟鍏ㄩ敊 | 鍘熷瀷 `(buffer, bytes, strides, encoding)`鈥斺€?*鍖呰璋冪敤鏂硅嚜宸辩殑鏁扮粍**锛屽悕瀛楀睘浜?`UserBufferMap_Add`锛泂trides 涓嶈兘涓?null |
| `TensorShape_CreateDimsSize` 缁村害鏄?`size_t*` | 鎸?`int*` 浼犱細琚鎴愬瀮鍦剧淮搴?鈫?CreateUserBuffer 杩斿洖绌?|
| 杈撳嚭灞傜‖缂栫爜鍙傝€冩ā鍨嬬殑 3 涓悕瀛?| 榛樿**涓嶈 SetOutputLayers**锛堢敤 dlc 鑷繁澹版槑鐨勮緭鍑猴級锛宍KATAGO_SNPE_OUTPUT_LAYERS=a,b,c` 鍙鐩?|
| XOR 瑙ｅ瘑 | **绉婚櫎**锛堝彧淇濈暀 ZIP 榄旀暟妫€鏌ワ紝闈?ZIP 鎶?鍒鍔犲瘑 dlc"锛?|
| 杈撳嚭鎵撳寘 | 鎸?*鍏冪礌鏁?*璇嗗埆 policy/pass/value/score/ownership锛堜笌 litert 鐨?packRaw 鍚岀瓥鐣ワ紝椤哄簭鏃犲叧锛?|

**绔埌绔獙璇?*锛堢湡鏈猴紝鑷骇 dlc + 鍏冩暟鎹瓨鏍癸級锛欱uild OK 鈫?杈撳叆缁戝畾
锛坄InputMask=361 / InputSpatial=7942 / InputGlobal=19`锛夆啋 Execute 鈫?鎵撳寘 鈫?**GTP 姝ｅ父钀藉瓙**锛坄genmove` 杩斿洖 D16/Q4/R17...锛夈€?
**DSP 宸叉墦閫氾紙鏍瑰洜锛歚ADSP_LIBRARY_PATH` 蹇呴』鍙湁涓€涓洰褰曪級**锛?
```
remote_handle_open_domain: dynamic loading failed for
file:///libSnpeHtpV73Skel.so?snpe_2_51_0_skel_handle_invoke&_modver=1.0&_dom=cdsp
(dlerror Undefined symbol "snpe_2_51_0_skel_handle_invoke_uri")
```

鐢ㄥ弬鑰冨紩鎿庡仛**鐜浜ゅ弶瀹為獙**锛堝悓涓€浜岃繘鍒躲€佸悓涓€妯″瀷锛屽彧鍙樿繖涓€涓幆澧冨彉閲忥級锛?浜旂粍瀵圭収閽夋浜嗚寰嬧€斺€?*鏄潯鐩暟閲忥紝涓嶆槸鍐呭**锛?
| `ADSP_LIBRARY_PATH` 鐨勫€?| 缁撴灉 |
| --- | --- |
| `鈥?files/app/hexagon`锛堝崟鏉＄洰锛?| 鉁?skel 鎵撳紑銆乣use SNPE on DSP`銆佽惤瀛?|
| `hexagon:;/system/鈥锛堟垜浠紩鎿庢嫾鍑虹殑鍊硷紝鍚垎鍙凤級 | 鉂?Undefined symbol |
| `hexagon:/system/lib/rfsa/adsp`锛堝啋鍙?涓€涓郴缁熺洰褰曪級 | 鉂?Undefined symbol |
| `hexagon:/data/local/tmp/绌虹洰褰昤锛?*绌虹洰褰曚篃鎸?*锛?| 鉂?Undefined symbol |
| `dir1:dir2`锛堜袱涓兘鏄湡 skel 鐩綍锛?| 鉂?Undefined symbol |

杩?*绌虹殑绗簩涓潯鐩?*閮戒細璁?DSP 渚?鏂囦欢鎵撳紑鎴愬姛浣嗙鍙疯В鏋愪负 undefined"鈥斺€攍oader
涓嶆姤鐪熷疄鍘熷洜銆備慨澶嶏紙`snpebackend.cpp` 鐨?`ensureAdspLibraryPath`锛夛細**鍊欓€夌洰褰曞彧鍙?绗竴涓瓨鍦ㄧ殑锛堟案杩滃崟鏉＄洰锛夈€佺粷涓嶈拷鍔犲師鍊?*锛涙棤鍊欓€夋椂鎶婂師鍊艰鎴愮涓€娈点€?杩涘叆鏃剁殑姣掑€?`;/system/lib/rfsa/adsp;鈥锛堝甫鍓嶅鍒嗗彿锛夌敱杩涚▼鏇存棭鐨勪唬鐮佸啓鍏ワ紝
鎵撳嵃鍦?`incoming ADSP_LIBRARY_PATH` 涓€琛岄噷鐣欎綔璇佹嵁銆?
淇鍚庯細`SNPEBuilder Runtime - 2`锛圖SP锛夈€?*568 涓畻瀛愬叏閮?`runtime=DSP` 楠岃瘉閫氳繃**
锛圕PU=0锛夈€丅uild OK銆丟TP 钀藉瓙 鉁撱€?
**褰撳墠閫熷害涓庝笅涓€姝?*锛氫笂闈㈢殑 DSP 宸茶窇鍦?**int8 閲忓寲 dlc** 涓婏紝**463 nnEval/s**
锛?0 鎵嬫悳绱㈡棩蹇?rows/s 绋冲畾 456-467锛沠loat 鐗堟槸 274锛孮NN int8 鏄?1098锛夈€?閲忓寲閾撅紙鍏ㄩ儴鍦?PC 涓婄敤 SDK 宸ュ叿瀹屾垚锛屼骇鐗╂槸鏈姞瀵?dlc锛夛細

```bash
# 1) 鏍″噯鏁版嵁锛欼nputMask(361)/InputSpatial(7942)/InputGlobal(19) 涓変釜 raw float锛?#    input_list 姣忚涓€涓牱鏈€侀『搴?= SNPE 杈撳叆搴忥紙Mask, Spatial, Global锛?# 2) 閲忓寲銆傛敞鎰忥細snpe-dlc-quant 鐩存帴閲忓寲鍑烘潵鐨?dlc 鍦ㄨ澶囦笂浼氭姤
#    "unexpected GraphHtpSettings option 66"锛堥噺鍖栧櫒鍐欏叆鐨勫浘璁剧疆锛孉pp 鐨?#    snpe_2_51_0 skel 涓嶈璇嗚繖涓柊 ID锛夛紝int8 I/O 璺緞鍥犳鎵ц澶辫触銆?#    鐢?qairt-quantizer 鍔?--preserve_io_datatype锛氬唴閮?int8銆佽緭鍏ヨ緭鍑轰繚鎸?#    float 鈥斺€?option66 浠嶅湪浣嗕笉鍐嶈嚧鍛斤紝涓旇蛋寮曟搸閲屽凡楠岃瘉杩囩殑 float 缂撳啿璺緞銆?python qairt-quantizer -i 20b_full.dlc -o 20b_pio.dlc \
    -l input_list.txt --preserve_io_datatype
```

**寮曟搸渚ч厤濂椾慨姝?*锛堝鐓?SDK 澶撮€愪釜鏍歌繃锛夛細

| 闂 | 淇 |
| --- | --- |
| `TfNGetMin/GetQuantizedStepSize` 缁戞垚 `(handle, float*)` 鍑哄弬 | 鍘熷瀷鏄?*鎸夊€艰繑鍥?float**鈥斺€旀棫缁戝畾璁?min/step 姘歌繙璇讳笉鍒帮紙鎵撳嵃鍑哄瀮鍦捐繑鍥炵爜锛夈€傚彧瀵?encType 10/11锛圱F8/TF16锛夎皟鐢?|
| TF-N 闆剁偣 | `stepFor0 = -128 - min/step`锛圱FLite 绾﹀畾锛夛紝encode `code=clamp(round(x/step)+stepFor0)`锛宒ecode `real=(code-stepFor0)*step` |
| int8 user buffer | `wrapAndAdd` 鎸夊眰鍒涘缓 TfN 缂栫爜銆佸瓧鑺傛闀挎寜 `elemSize` 璁＄畻锛涜緭鍏ラ噺鍖栧埌 `int8_t` 鏆傚瓨锛坄reserve` 闃叉寚閽堝け鏁堬級锛岃緭鍑烘墽琛屽悗鍙嶉噺鍖?|
| 閲忓寲鍙傛暟鏉ユ簮 | `IBufferAttributes_GetEncoding_Ref` + `GetEncodingType`锛?0=TF8锛? `TfN_GetMin/GetQuantizedStepSize`锛沠loat dlc 涓?encoding 鏄?FLOAT 绫诲瀷銆佽烦杩?|

**閫熷害宸窛鐨勭幇鐘朵笌宸叉帓闄ら」**锛?63~467 vs QNN 鐨?1098锛屽崟娆?Execute 鎶樼畻
2.06ms vs 0.91ms锛屼笌鎵归噺鏃犲叧鈥斺€擥TP 閲屼袱杈归兘鏄?batch鈮?锛宐enchmarknn batch16
涓嬪悓鏍?486锛岃鏄庢槸 DSP 渚ф瘡娆℃墽琛屾湰韬殑鎴愭湰锛夛細

宸插疄娴嬫帓闄ょ殑瀚岀枒锛?
| 瀚岀枒 | 缁撹 |
| --- | --- |
| SNPE VERBOSE 鏃ュ織娲祦锛?0鎵?2.4涓囪锛?| 涓㈠純 stderr 鍙湁 +5%锛?63鈫?86锛?|
| 鎵归噺缁撴瀯 / 姣忔鎵ц鐨勫浐瀹氬紑閿€ | batch1 涓?batch16 姣忚鍚屼环 鈫?鏄瘡琛屾垚鏈?|
| 绠楀瓙鏁?铻嶅悎搴?| dlc 284 vs tflite 307锛岀浉褰?|
| 鎬ц兘妗ｄ綅 | 0鈫?锛?64鈫?88锛屽凡鐢ㄦ渶浼橈紙5=BURST锛屾敞閲婃浘璇爣 sustained-high锛?|
| preserve_io vs 榛樿閲忓寲 | 涓よ€呴兘 463~467锛屾棤鍏?|

**鍓╀笅鐨勪富璇佹嵁锛氶噺鍖栧浘鍦?FP16 妯″紡涓嬫墽琛?*鈥斺€旈噺鍖栫増鏃ュ織鏈?`FP16 precision enabled for graph`锛坒loat 鐗堝彧鏈?`precision mode is hybrid`锛夛紝
HTP 璺?fp16 鈮?鎱?2脳锛屾瀵逛笂 2.25脳 鐨勫樊璺濄€備笌涔嬬籂缂犵殑鏄?**option66**锛?QAIRT 2.40 鐨勯噺鍖栧櫒缁?dlc 鍐欏叆鐨勫浘璁剧疆 `GraphHtpSettings option 66`锛孉pp 鐨?`snpe_2_51_0` skel 涓嶈璇嗏€斺€?*int8-I/O 鐨?dlc 浼氱洿鎺ユ墽琛屽け璐ワ紝float-I/O 鏃堕潪鑷村懡**
锛堟棩蹇椾粛鏈夎閿欒浣嗚兘璺戯級銆傝繖鏄?*宸ュ叿閾撅紙2.40锛変笌 App 杩愯鏃讹紙2.51锛夌殑鐗堟湰閿欓厤**锛?
- 鐢?SDK 鑷甫鏁村鏍堬紙libSNPE2.40 + 閰嶅鏃犵増鏈彿 skel锛夛細option66 娑堝け 鉁擄紝浣?  璇ョ粍鍚堜笅閮ㄥ垎绠楀瓙鎺夊埌 GPU銆佸浘琚垏鎴?娈碉紝鍙嶈€屽彧鏈?280锛涗笖娣锋惌锛圓pp 鐨?  libSNPE + SDK 鐨?skel锛変細 `runtime=DSP not available` 鎺夊埌 GPU/CPU锛?4/s锛夆€斺€?  **涓ゅ鏍堝繀椤绘暣浣撴垚瀵规浛鎹紝涓嶈兘娣?*銆?- `--use_quantize_v2`銆乣--preserve_io_datatype`銆乣snpe-dlc-quant` 涓?  `qairt-quantizer` 鐨勪骇鐗╅兘甯?option66锛堟垨 fp16锛夛紝娌℃湁寮€鍏宠兘鍏虫帀銆?
**涓嬩竴姝ワ紙鎸夋€т环姣旓級**锛氣憼 鎵?SNPE 2.51 鏃朵唬鐨?SDK/宸ュ叿浜у嚭鍖归厤 skel 鐨勯噺鍖?dlc锛堟牴娌伙級锛涒憽 瀹氫綅 QAIRT2.40 杈撳嚭閲岃Е鍙?fp16/option66 鐨勫叿浣撹缃苟浠?dlc 涓?鍓旈櫎锛堥渶瑕?model proto schema锛屽彲浠?QNN 寮€婧愭牱渚嬫嬁锛夛紱鈶?鐭湡鎺ュ彈 463銆?娉ㄦ剰 `scripts/quantize_dlc.py` 閲岀殑閰嶆柟浜у嚭鐨勫氨鏄綋鍓嶈繖涓?463 閰嶇疆銆?
### 鏈€鏂帮細912-915 nnEval/s锛堟妸1.20脳 宸窛閽変綇鐨勫洓涓慨澶嶏級

涓婇潰鐨?63 鏄腑闂存€侊紱鍙犲姞涓嬮潰鍥涗釜淇鍚庯紝**鍚屼竴鍙版満鍣?10 鎵嬫悳绱㈡棩蹇椾袱娆¤繛璺?912 / 915 nnEval/s锛宺euse 2.8-3.0锛岃繛璺戦浂宕╂簝**锛圦NN 鍙傝€?098 鈫?宸窛1.20脳锛夛細

1. **`SetOutputLayers`锛堝瓨鏍圭9瀛楁锛?*鈥斺€擲NPE 榛樿**鍙毚闇?涓緭鍑?*锛?   value/score/ownership/pass 鍏ㄤ涪锛坮euse 閫€鍖栧埌7-13銆乿alue 鎭?锛夈€傚弬鑰冨紩鎿?   鐨勭鍙疯〃閲屽氨鏈?`SetOutputLayers`锛岃繖鏄畠鎷垮叏浜斾釜澶寸殑鏂瑰紡銆傝妭鐐瑰悕锛堜笉鏄?   寮犻噺鍚嶏紒寮犻噺鍚嶆姤204锛夛細`p2/w,matmulpass,v3/w,sv3/w,vownership/w` 鈥斺€?鍐欒繘
   鎴戜滑鑷繁鐨勫瓨鏍圭9涓?token锛坄make_snpe_stub.py --output-layers`锛夛紝寮曟搸瑙ｆ瀽
   鍚庤缃紱`KATAGO_SNPE_OUTPUT_LAYERS` 鍙鐩栵紝鏃?瀛楁瀛樻牴鑷姩鍥為€€銆?2. **I/O 瀵硅薄甯搁┗鍖栵紙`ioBuilt`锛?*鈥斺€斿師鍏堟瘡娆?eval 寤?閿€ map/缂栫爜/缂撳啿锛?   SNPE 鍐呴儴鐣欐偓绌烘寚閽?鈫?`Snpe_SNPE_ExecuteUserBuffers` 鍐?null+8 鐨勫伓鍙?   SIGSEGV锛坱ombstone 绗﹀彿鍖栫‘璁わ級銆傜幇鍦ㄩ娆?eval 鍒涘缓銆佷箣鍚庡鐢紝
   `freeComputeHandle` 缁熶竴閲婃斁锛涢『甯︽秷鎺夋瘡 eval 鐨勫璞″紑閿€銆?3. **TF-N 鏃犵鍙风害瀹?*鈥斺€旀寜鏈夌鍙?鈭?28..127)瑙ｈ杈撳嚭鏄瀮鍦撅紙reuse 97銆佹
   鍑虹晫锛夈€傜敤 `snpe-net-run` 榛戠洅鏍囧畾鎷垮埌 **SNPE 鑷繁浜у嚭鐨?int8 鐮?*涓庡畠鑷?   宸辩殑 float 杈撳嚭瀵圭収锛歚real = min + code脳step`銆佺爜绌洪棿0..255銆佺紪鐮佽〃
   `offset=-238` 鍗?`zp=238` 鈥斺€?涓?`stepFor0 = round(鈭抦in/step)` 閫愪綅鍚诲悎銆?   鎸夋淇鍚庣潃娉曞畬鍏ㄦ甯搞€俙KATAGO_SNPE_TF_SIGNED=1` 淇濈暀鏈夌鍙峰彉浣撳彲 A/B銆?4. **鏃ュ織绾у埆**鈥斺€擿buildSnpeHandle` 鏇炬妸绾у埆寮哄埗鍥?VERBOSE(4)锛?0鎵?2涓囪
   stderr 鐨勭湡姝ｆ潵婧愶紝loadApi 璁剧殑 WARN 琚畠瑕嗙洊锛夆啋 鏀瑰洖 WARN(2)銆?
閰嶇疆缁勫悎锛?*涓ゅ鏍堝繀椤绘垚瀵规浛鎹?*锛夛細`snpelibs/`锛圫DK 鐨?libSNPE +
libSnpeHtpPrepare + libSnpeHtpV73Stub锛夌疆椤?LD_LIBRARY_PATH + 妯″瀷鏃?`hexagon/`锛圫DK 鐨勬棤鐗堟湰鍙?skel锛夆啋 option66=0銆丗P16 琛?0銆?68 绠楀瓙鍏?DSP锛?App 鐨?libSNPE 閰?SDK 鐨?skel 浼?`runtime=DSP not available` 鎺夊埌 GPU/CPU
锛?4/s锛夆€斺€旀贩鎼繀鐐搞€俰nt8-I/O 鐢?`snpe-dlc-quant` 鐨勪骇鐗╋紙5杈撳嚭榻愶級锛?`qairt-quantizer` 榛樿淇?float I/O銆?
鍓╀綑1.20脳 鐨勫綊鍥狅紙`KATAGO_SNPE_TIME=1` 鍒嗘璁℃椂锛?700+ 鏍锋湰锛夛細

| 娈?| 鑰楁椂 | 鍗犳瘮 |
| --- | --- | --- |
| Stage1 鐗瑰緛鏋勫缓 | 0.05 ms | 0.6% |
| 缁戝畾+閲忓寲 | 0.17 ms | 2.2% |
| **Execute锛堝惈鎺掗槦锛?* | **7.85 ms** | **97.1%** |
| 鍙嶉噺鍖?鎵撳寘 | ~0 | ~0 |

- **host 渚у彧鏈?.9%锛屾棤鍙紭鍖?*锛涚函 DSP 渚ф墽琛屻€?- GTP 閲?**99% 鏄?batch=1**锛沚enchmarknn(batch16)=947 涓?GTP 鐨?12 鍚岄噺绾э紝
  鎹㈢畻 DSP 鏈嶅姟鏃堕棿 batch1鈮?.06ms/琛屻€乥atch16鈮?.06ms/琛?鈥斺€?**绾挎€с€佹棤鍥哄畾
  寮€閿€鍙憡锛岃皟鎵归噺鏃犵泭**銆?- 閲忓寲鏃嬮挳鍏ㄩ儴瀹炴祴鏃犻€熷害鍙樺寲锛埪?.01ms锛夛細`--use_per_channel_quantization`銆?  `--use_encoding_optimizations`銆?- SNPE 鑷甫 profiling 璇讳笉鍒帮紙C API 娌℃湁 GetRuntimeProfilingInfo锛?  level1/2 鍙骇鐢?"Failed to find profile handle" 鎶ラ敊锛夛紱builder 鐨勫叾浣?  setter锛圥latformConfig 绛夛級鍙鐩?GL/GPU锛屾棤 HTP 鍥句紭鍖栨棆閽€?- **缁撹锛氭畫宸湪 HTP 鍥炬墽琛屽唴閮紙IR/璋冪敤灞傦級锛屾棆閽潰宸叉寮忕┓灏?*鈥斺€旇瘉鎹摼锛?  1. **鍥句晶 A/B锛堝悇3娆″共鍑€娴嬮噺锛?*锛氶粯璁?/ `ir_optimizer_mainline` /
     `ir_optimizer_experimental` 涓夋。鍏ㄩ儴钀藉湪 **891-921 鐨勫悓涓€鍣０甯?*
     锛堝潎鍊?98 vs903锛屽樊0.5%锛夛紱`--use_per_channel_quantization`銆?     `--use_encoding_optimizations` 涔熼浂鍙樺寲锛?.86 vs7.85ms/batch1锛夈€?  2. **DSP 渚у浘閫夐」涓?QNN 璺緞閫愰」鐩稿悓**锛堜袱杈?verbose 鏃ュ織瀵规瘮锛夛細
     `enable_advanced_activation_fusion=1`銆乣use_standard_optimizations=1`銆?     `fuse_memgroups=-4`銆乣vtcm_size=8388608`銆乣hvx_threads=-1鈫抦ax4`銆?     `enable_dlbc=0`銆乣optimization_registry_list=core,test` 鈥斺€?鍏ㄧ瓑銆?     HVX/DLBC/铻嶅悎/HMX 閰嶇疆閮戒笉鏄樊寮傛潵婧愩€?  3. 妗ｄ綅銆佹棩蹇椼€佹壒閲忋€乭ost 鍗犳瘮锛?.9%锛夋鍓嶅潎宸叉帓闄ゃ€?  鈫?鍚屼竴鍚庣銆佸悓涓€濂楄繍琛屾椂閫夐」锛屾畫宸彧鑳芥潵鑷?**ONNX鈫抎lc 涓?TFLite鈫扱NN 涓ゆ潯
  杞崲绠＄嚎浜у嚭鐨勫浘鏈韩**锛圫NPE 灏佽灞傜殑鍥哄畾寮€閿€宸茬敱"鎵归噺绾挎€?瀹為獙璇佷吉锛?  batch1 涓?batch16 姣忚鍚屼环 鈫?鏃犲浐瀹氬紑閿€鍙憡锛夈€傚伐鍏烽摼鍐呭凡鏃犲彲鐢ㄦ潬鏉嗭紱
  缁х画缂╁樊闇€瑕佹崲杞崲绠＄嚎锛堝鎶婃垜浠殑 tflite 鍥惧杺缁?QNN锛夋垨绛夋柊宸ュ叿鐨勫浘浼樺寲銆?
### 鍙傝€?dlc 瑙ｅ墫锛堣В瀵嗗悗纭锛夛細瀹冧滑鏄?FP16锛屼粠鏈噺鍖?
App 鑷甫鐨勪袱涓?dlc 鏄?XOR 娣锋穯鐨勶紱瀵嗛挜鍦?git 鍘嗗彶锛坄f79ad962` 寮曞叆銆乣b71fa288`
鏀瑰唴瀛樿В瀵嗐€乣43c3a493` 鎸夊喅绛栫Щ鍑哄伐浣滄爲锛夛紝鍒嗘瀽鐢ㄨВ瀵嗗壇鏈?`D:\DS\go\*_dec.dlc`锛?0瀛楄妭寰幆 XOR锛岄4瀛楄妭 `PK\x03\x04` 鏍￠獙閫氳繃锛夈€傜粨璁猴細

- **涓や釜鍙傝€?dlc 閮芥病鏈夐噺鍖?*锛歚snpe-onnx-to-dlc` 鐩存帴浜у嚭銆乣float_bitwidth=16`銆?  浜斾釜杈撳嚭寮犻噺鍏ㄦ槸 `Float_16`銆佹棤浠讳綍缂栫爜琛紝鍏冩暟鎹噷**杩為噺鍖栧櫒鍛戒护閮芥病鏈?*銆?  App 浠庝笉閲忓寲 鈫?浠庝笉浜х敓 option66 鈫?浠庢湭鎾炶繃 skel 鎷掓敹鍥捐缃繖鍫靛銆?- **`.dlc` 涓嶆槸閲忓寲浜х墿**锛氬畠鏄珮閫氱殑妯″瀷瀹瑰櫒锛坺ip锛歱roto + params + metadata锛夛紝
  瑁呬粈涔堢簿搴﹂兘琛屸€斺€斿悓涓€鏍煎紡鍦ㄦ湰浠撳簱閲屽氨鏈変笁绉嶏細`Float_32`锛堟垜浠殑 float 鐗?  89.8MB锛夈€乣Float_16`锛堝弬鑰冿級銆乣uFxp_8`锛堟垜浠殑 int8 鐗?23MB锛夈€侶TP 鏈韩
  fp32/fp16/int8 閮借兘绠楋紙鏃ュ織閲岀殑 `Graph precision mode is hybrid` 鍗充负姝わ級銆?- **"瀛樻牴 + 鏈綋"涓や釜鏂囦欢鏄?KataGo/BadukAI 鐨勭害瀹氾紝涓庨珮閫氭棤鍏?*锛欿ataGo 鐨?  `-model X.bin.gz` 瑕佽瀹冨師鐢熺殑鎻忚堪澶达紙name / modelVersion / 22 / 19 /
  閫氶亾鏁扳€斺€旀鏄瓨鏍归偅8涓瓧娈碉紝涓€涓瓧涓嶅锛夛紝BadukAI 澶嶇敤杩欏鎺ュ彛锛氬瓨鏍瑰彧缁?  鍏冩暟鎹紝鍚屽悕 `.dlc` 褰撴湰浣擄紝寮曟搸鎸?`kata.bin.gz -> kata.dlc` 鎺ㄥ璺緞銆?  鎴戜滑鐨?`make_stub.py` / `make_snpe_stub.py` 娌跨敤鍚屼竴绾﹀畾锛堢9瀛楁鏄湰浠撳簱鐨?  鎵╁睍锛歋etOutputLayers 鐢ㄧ殑鑺傜偣鍚嶏級銆?- 鍙傝€冩ā鍨嬫槸 transformer 娣峰悎缁撴瀯锛坄RmsNorm脳66銆丼oftmax脳33銆丮atMul脳66銆?  FullyConnected脳187`锛?0M 鍙傛暟锛夛紝涓庢垜浠殑 b20c256 绾?CNN锛?3.5M锛変笉鍚屾棌锛?  **閫熷害涓嶅彲浜掓瘮**锛涘畠鐨勮緭鍑鸿妭鐐瑰悕鏄?  `OutputPolicyPass/OutputPolicy/OutputValue/OutputScoreValue/OutputOwnership`銆?- **鏈粨搴撹矾绾夸笉鍙橈細int8**鈥斺€斿悓鍙傛暟閲忎笅 int8 鐨?DSP 鍚炲悙浼樹簬 fp16锛堝弬鑰冮€?  fp16 鏄厤鏍″噯鐨勭渷浜嬪仛娉曪紝涓嶆槸閫熷害閫夋嫨锛夛紱鎴戜滑鐨勯噺鍖栭摼
  锛坄scripts/quantize_dlc.py` + snpe-dlc-quant锛夌户缁骇鍑?int8 dlc銆?
### 鏂扮増宸ュ叿閾惧凡鍒颁綅锛歈AIRT2.51 鍖归厤杩愯鏃讹紝鍏嶆崲鏍?
浠?Qualcomm softwarecenter 鍖垮悕鐩撮摼鎷垮埌涓庤澶囪繍琛屾椂**鍚屾瀯寤烘棩鏈?*鐨勫伐鍏烽摼
锛坄v2.51.0.260929.zip`锛?.77GB锛宍fetch-quant-tools.sh` 鐨?URL 瑙勫緥鍗冲彲鐢級锛?鐢ㄥ畠閲嶈窇鏁存潯閾撅紙converter + snpe-dlc-quant 鍚屾簮锛夛細

- **Python 鏄?.10**锛?.51 鐨?Windows 鍖呭彧甯?`Py310/Py312` 鐨?pyd锛?.8 娌℃湁妯″潡锛?  3.12 鍙堝垹浜?`distutils`锛夛紱`onnx` 瑕侀拤 `==1.16.2`锛堟柊鐗堟病鏈?`onnx.version`锛夛紝
  鍙﹂渶 `numpy pyyaml tqdm protobuf packaging`銆?- **input_list 椤哄簭璺熺潃 dlc 璧?*锛?.51 杞崲鍣ㄥ０鏄庣殑杈撳叆搴忔槸
  `InputSpatial, InputGlobal, InputMask`锛堟棫2.40閾炬槸 Mask, Spatial, Global锛夛紝
  鐢?`qairt-dlc-info` 鐨?Input Name 琛ㄤ负鍑嗭紱椤哄簭閿欎簡鎶?  `populateInputTensorFromFiles failed ... index N`銆?- **缁撴灉锛圓pp 鑷杩愯鏃讹紝涓嶆崲鏍堬級**锛?*901 nnEval/s**銆乺euse3.08銆?  transport 閿欒0銆佽惤瀛愭甯搞€俹ption66 浠嶇劧鎵撳嵃浣?*闈炶嚧鍛?*鈥斺€斿尮閰嶇殑
  宸ュ叿閾?杩愯鏃朵笅瀹冧笉鍐嶉樆鏂?int8-I/O 鎵ц锛堟棫宸ュ叿鐨勫悓娆句骇鐗╂槸浼氭墽琛屽け璐ョ殑锛夈€?  閮ㄧ讲鍥犳绠€鍖栵細涓嶉渶瑕?`snpelibs/` 鎹㈡爤锛孉pp 鍘熺敓 libSNPE + 鍘熺敓 skel 鍗冲彲銆?
| 閰嶇疆 | nnEval/s |
| --- | --- |
| float dlc |274 |
| int8 + QAIRT2.40 SDK 鏍堬紙鎹㈡爤锛墊912 |
| **int8 + QAIRT2.51 宸ュ叿 + App 杩愯鏃讹紙鏈厤鏂癸級** | **901** |
| QNN int8锛堝弬鑰冭矾寰勶級|1098 |

`quantize_dlc.py` 宸插悓姝ワ細榛樿璧?`snpe-dlc-quant`锛坄--use_enhanced_quantizer`锛夈€?杈撳叆搴忔敼涓?.51澹版槑搴忋€乨ocstring 璁板綍浜?python3.10/onnx 鐗堟湰涓?option66 鐨?鍖归厤瑙勫垯锛沗qairt-quantizer` 闄嶇骇涓烘棤缁忓吀宸ュ叿鏃剁殑澶囬€夈€?
### 瀵圭収 B 瀹屾垚锛?1b transformer 涓?SNPE 鏄捐憲蹇簬 QNN锛堟灦鏋勭浉鍏筹級

鑷缓浜?b11c768锛坱ransformer锛?0M锛夌殑涓ゆ潯鍚庣閾捐矾锛?*鍚屼竴鏉冮噸銆佸悓鍙ｅ緞10鎵?*锛?
| 鍚庣 | nnEval/s | 鏈哄埗 |
| --- | --- | --- |
| **SNPE锛坕nt8 dlc锛?* | **20** | qairt-converter 鏁村浘缂栬繘 HTP锛屽崟鍥炬墽琛?|
| **QNN锛坕nt8 tflite锛孴FLite 浠ｇ悊锛?* | **9** | `Replacing2483/2549 nodes`鈥斺€?66涓妭鐐规湭琚唬鐞嗘帴绠★紝**纰庢垚67涓垎鍖?*锛孨PU鈫擟PU 鍙嶅鍚屾 |

缁撳悎 CNN 鐨勭粨鏋滐紙20b锛歈NN1098 > SNPE898锛夛紝**蹇參鏄灦鏋勭浉鍏崇殑**锛?
- **CNN锛歈NN 蹇?.2脳**鈥斺€斾唬鐞嗗叏鐩樻帴绠?+ SNPE 鍥句晶娈嬪樊锛堜笂涓€鑺傚凡褰掑洜锛夈€?- **Transformer锛歋NPE 蹇?.2脳**鈥斺€擲NPE 鐨勮浆鎹㈠櫒鎶?RmsNorm/attention 鏁村浘缂栬瘧鍒?  HTP锛汿FLite鈫扱NN 浠ｇ悊瀵硅繖绫荤畻瀛愬洖閫€ CPU锛屽垎鍖哄悓姝ュ紑閿€鍚冩帀涓€鍒囥€?  "SNPE 搴旇鏇村揩"鐨勭洿瑙?*鍦ㄦ柊鏋舵瀯涓婃垚绔?*銆?- 锛堝弬鑰冨紩鎿庣殑 fp16 鐗堝悓妯″瀷娴嬪緱22 rows/s锛屼笌鎴戜滑鐨?int8 鐗?0鍩烘湰鎸佸钩鈥斺€?  杩欎釜妯″瀷涓婄簿搴︿笉鏄彉閲忥紝**鍥剧紪璇戞柟寮忔墠鏄?*銆傦級

鑷缓閾捐矾锛堝叏閮ㄥ彲澶嶇幇锛夛細
1. 瀹樼綉涓嬭浇鍏ㄩ噺 `kata1-tf3-b11c768-s12382M-d6533M.bin.gz`锛?49.9MB锛孶RL 瑙勫緥瑙?   `nets.html`锛夛紱
2. `build-onnx/katago.exe dumponnx` 瀵煎嚭 ONNX鈥斺€?*鏈粨搴撴敮鎸?nbt transformer**
   锛坄transformerNHWC=true`锛夛紱
3. 鐢?onnx 琛ヤ竵鎶?870澶勭鍙?batch 缁撮拤姝讳负1锛堝惁鍒?QNN 浠ｇ悊浠?   "dynamic-sized tensor" 鎷掑浘锛屽洖閫€ CPU 闈欓粯璺戜笉鍔級锛?4. `onnx2tf` 鈫?`quantize_tflite.py`锛?*鐪熷疄灞€闈㈡牎鍑?*锛岃銆岀湡瀹炲眬闈㈡牎鍑嗐€嶏級鈫?int8 tflite锛?5. SNPE 渚?`qairt-converter` 鈫?`snpe-dlc-quant` 鈫?int8 dlc锛?   瀛樻牴锛歭itert 璺緞璧?SidecarDesc 鍥為€€锛?瀛楁澶?榛樿鍊硷級锛孲NPE 璺緞璧?   8瀛楁绠€鍖栬В鏋愨€斺€斾袱濂楄В鏋愬櫒骞跺瓨锛屾祴璇曟椂 `clean_measure.sh` 鎸夊瓨鍦ㄦ€ф嫹璐?   `.dlc`/`.tflite` 鍏勫紵鏂囦欢锛岄伩鍏嶆棫鍏勫紵娈嬬暀瀵艰嚧 dispatch 璧伴敊鍚庣銆?
### fp16 璋滈锛氬弬鑰?dlc 纭槸 fp16锛堥潪 int8锛夛紝鎱㈠湪鎴戜滑瀵煎嚭鍥剧殑 rope 缁撴瀯

璐ㄧ枒"鍔犲瘑娣锋穯浜?int8 鏁版嵁"鈫?涓夋潯璇佹嵁鎺掗櫎锛?1. **XOR 鏄叏鏈夊叏鏃?*锛歾ip 鑳借 `qairt-dlc-info` 瀹屾暣瑙ｆ瀽锛?862绠楀瓙鍏ㄥ垪鍑猴級
   = 瀵嗛挜姝ｇ‘銆佽В瀵嗗悗涓庡師鏂囦欢閫愬瓧鑺備竴鑷达紝涓嶅瓨鍦?钘忎綇涓€閮ㄥ垎"锛?2. **缂栫爜瀵圭収瀹為獙**锛堝悓涓€宸ュ叿锛夛細鎴戜滑鐨?int8 dlc 鈫?`uFxp_8 脳3820`銆?   **1910/1910 琛岄兘甯︾紪鐮?*锛涘弬鑰?dlc 鈫?`Float_16 脳3724`銆?*0 琛岀紪鐮?*锛?   涓?纭畾鏈噺鍖?鐨勮嚜浜?fp16 瀹屽叏鍚岀鍚?鈫?**鍙傝€冪‘鏄函 fp16**锛?3. `float_bitwidth=16` 鏄?*杞崲鍣ㄥ弬鏁?*锛堣褰曡浆鎹㈤樁娈碉級锛岄噺鍖栨槸涔嬪悗鍗曠嫭涓€姝?   鈥斺€斿崟鐪嬪畠纭疄涓嶈兘瀹氱姜锛屾墍浠ユ墠瑕佸仛绗?鏉＄殑鍐呴儴寮犻噺妫€鏌ャ€?
閫熷害鐭╅樀锛堝悓涓€ s12382M銆佸悓鍙ｅ緞10鎵嬨€佸叏閮ㄧ‘璁よ窇 DSP锛夛細

| 浜х墿 | nnEval/s | 缁撴瀯鐗瑰緛 |
| --- | --- | --- |
| 鎴戜滑 int8 dlc | **20** | 涓庡弬鑰冪粨鏋勫樊寮備笉褰卞搷 int8 璺緞 |
| 鎴戜滑 fp16锛圢HWC 瀵煎嚭锛?| 6 | Gather脳66銆丗C脳253 |
| 鎴戜滑 fp16锛圢CHW 瀵煎嚭锛?| 11 | Gather脳66銆丗C鈫?锛圕onv脳266锛?|
| 鍙傝€?fp16锛坰12002M锛?| **22** | **Gather=0**銆乺ope=Transpose+Conv2d銆丆onv79/FC187 |

**缁撹**锛氬悓閫燂紙22鈮?0锛変笉鏄洜涓哄弬鑰冩槸 int8锛岃€屾槸**缂栬瘧寰楀ソ鐨?fp16 涓?int8 鍦?HTP 涓婂悓绾?*锛涙垜浠殑 fp16 鎱㈡槸**瀵煎嚭鍥剧粨鏋勯棶棰?*鈥斺€旀垜浠殑 `dumponnx` 鎶?rope
鐨勭浉閭诲浜ゆ崲瀹炵幇涓?**Gather脳66**锛屽弬鑰冪殑杞崲绠＄嚎灏嗗叾鍖栦负 **Transpose+Conv2d**
锛? Gather锛夛紝涓?normactconv 鎴戜滑瀵煎嚭涓?FC銆佸弬鑰冧负 Conv2d銆俰nt8 璺緞瀵硅繖浜?缁撴瀯涓嶆晱鎰燂紙20锛夛紝fp16 璺緞鏁忔劅锛?鈫?1锛屽幓鎺?Gather 棰勬湡鍒?~22锛夈€傚伐鍏风増鏈?锛?.51 鍚屾宸ュ叿浠?锛夈€佷紭鍖栧櫒妗ｄ綅銆佽繍琛屾椂褰掑睘锛堝叏 DSP锛夊潎宸叉帓闄わ紱`--onnx_enable_rope_fusion` 鐨?pass 璺戜簡浣嗘湭鍖归厤鎴戜滑鐨?rope 妯″紡銆?*涓嬩竴姝ワ細鍦ㄥ鍑哄櫒鎴?ONNX 鍚庡鐞嗛噷鎶?rope_swap 鐨?Gather 鏀瑰啓涓哄弬鑰冪殑 Transpose+Conv2d 褰㈠紡**銆?
### 涓€娆¤蛋鍋忕殑瀹炴祴锛氬悎鎴愭牎鍑嗙殑楂樿宸浘璁╀汉浠ヤ负璇ヨ浆 fp16

鐢?`snpe-net-run`锛圵indows/CPU锛?2 涓悎鎴愭牱鏈紝float32 涓哄熀鍑嗭級娴嬭嚜浜?int8 dlc
鏃讹紝璇樊鐪嬭捣鏉ュ緢澶э細

| 杈撳嚭 | int8 vs float32锛?*鍚堟垚鏍″噯 + PC/CPU 璺緞锛屽凡浣滃簾鐨勬祴娉?*锛?|
| --- | --- |
| OutputPolicy | KL=0.057锛宮ax\|螖\|=2.45 logits |
| OutputValue | 鐩稿 max\|螖\|=47% |
| OutputScoreValue | 鐩稿 max\|螖\|=65% |
| OutputPolicyPass | 鐩稿 max\|螖\|=37% |
| OutputOwnership | max\|螖\|=0.41 |

褰撴椂鎹鍒ゆ柇"int8 绮惧害涓嶈锛屽簲璇ヤ慨 fp16"銆?*杩欎釜鍒ゆ柇寤虹珛鍦ㄤ袱涓敊璇笂**锛屽悗鏉?閮借鎺ㄧ炕浜嗭細涓€鏄牎鍑嗙敤鍚堟垚闅忔満鏁帮紙鎹㈡垚 50 涓湡瀹炲眬闈㈠悗 11b 鐨?policy KL 浠?0.4541 闄嶅埌 0.0468锛夛紝浜屾槸杩欑粍鏁版槸鍦?Windows CPU 璺緞涓婃祴鐨勩€佹牴鏈病璧板埌 dlc 鐨?int8 杈撳叆/婵€娲荤紪鐮侊紙璇﹁涓婁竴鑺傛暀璁?2锛夈€俧p16 鏈韩浠嶅湪 PC 涓婃棤娉曠洿鎺ユ瘮锛圕PU
鍚庣鎷掓敹 fp16 鍥撅細`No backend could validate Op=InputMask/sum`锛夈€?
**鎵€浠ョ粨璁哄弽杩囨潵浜?*锛氬湪鐪熷疄灞€闈㈡牎鍑嗕笅 int8 鐨勭簿搴﹁冻澶燂紝鑰?fp16 鐨勯€熷害浼樺娍鍦ㄨ繖
鍙版満鍣ㄤ笂涓嶆垚绔嬶紙鍥剧粨鏋勫畬鍏ㄥ榻愬悗浠嶆參 2.3 鍊嶏紝瑙佸悗涓よ妭鐨?runlist 鍒嗘瀽锛夈€傜簿搴︿笉
鍐嶆槸闇€瑕佽浆 fp16 鐨勭悊鐢便€?
### 鐪熷疄灞€闈㈡牎鍑嗭紙鏈€缁堟柟妗堢殑涓€閮ㄥ垎锛夛細鐣欏嚭娴嬭瘯 policy KL 鏀瑰杽 9.7脳锛?0b 閫夌偣涓€鑷寸巼 75%鈫?2%

寮曟搸鐨?**`KATAGO_DUMP_INPUTS=<dir>`** 鍦?`getOutput` Stage1 涔嬪悗銆佹寜琛屽啓鍑?`spatial/global/mask_NNNN.raw`鈥斺€?*姝ｆ槸 dlc 瀹為檯鏀跺埌鐨勫瓧鑺?*锛圢CHW銆佸凡鍋氬畬
瀵圭О鍙樻崲锛夈€傝窇 20 鎵嬫鍗冲彲鏀堕泦鍑犲崄涓湡瀹炲眬闈紙瀹炴祴 62 涓級銆?
鍒囧垎锛?*鍓?50 鍋氭牎鍑嗐€佸悗 12 鐣欏嚭鍋氭祴璇曪紝缁濅笉娣风敤**
锛坄scripts/make_calibration.py --holdout 12` 浼氬啓杩?`split.json`锛夈€?
**11b transformer锛岀暀鍑?12 涓湡瀹炲眬闈紝鐪熸満 DSP锛宖loat32 涓哄熀鍑?*
锛坄snpe-net-run --use_dsp`锛孉ndroid 鐗堝伐鍏峰湪 `bin/aarch64-android/`锛夛細

| int8 dlc | policy KL | policy max\|螖\| | Score/Value 鐩稿璇樊(鍧? |
| --- | --- | --- | --- |
| 鍚堟垚鏍″噯 | 0.4541 | 2.49 | ~0.27 / ~0.21 |
| **鐪熷疄鏍″噯锛?0 灞€闈級** | **0.0468**锛?.7脳鈫擄級 | **1.47** | **~0.16 / ~0.13** |

**20b锛堢敓浜фā鍨嬶級锛屽悓鏍?12 涓暀鍑虹湡瀹炲眬闈?*锛?
| int8 dlc | policy KL | policy max\|螖\| | **top-1 閫夌偣涓€鑷?* |
| --- | --- | --- | --- |
| 鍚堟垚鏍″噯 | 0.0946 | 1.79 | 9/12 |
| **鐪熷疄鏍″噯锛?0 灞€闈級** | **0.0778** | 1.66 | **11/12** |

閫熷害涓嶅彈褰卞搷锛?0b 鐪熷疄鏍″噯鐗?**942 nnEval/s**锛堝悎鎴愮増 912-915锛屽櫔澹板唴锛夈€?CNN 瀵规牎鍑嗕笉濡?transformer 鏁忔劅锛屾墍浠?20b 鐨?KL 鏀瑰杽骞呭害锛?8%锛夎繙灏忎簬 11b
锛?.7脳锛夛紝浣?*閫夌偣涓€鑷寸巼浠?75% 鎻愬埌 92%** 鏄疄璐ㄦ敹鐩娿€?
**涓変釜鏂规硶璁烘暀璁紙閮借俯杩囷紝鍐欎笅鏉ラ伩鍏嶅啀鐘級**锛?1. **娴嬭瘯闆嗗繀椤讳笌鏍″噯鍚屽垎甯?*锛氭渶鍒濇嬁"鍚堟垚闅忔満"褰撴祴璇曢泦锛岀湡瀹炴牎鍑嗗弽鑰?   "鏇村樊"锛坧olicy KL 0.36鈫?.36锛夆€斺€旂函灞?OOD 閿欒锛屾崲鐣欏嚭鐪熷疄娴嬭瘯绔嬪嵆鍙嶈浆锛?2. **Windows CPU 鍚庣娴嬩笉浜嗘牎鍑嗘晥鏋?*锛歚snpe-net-run` PC 鐗堟棤 DSP 杩愯鏃讹紝
   CPU 璺緞鎶婅緭鍏ュ綋 float 鐩村杺锛堜笉璧?dlc 鐨勮緭鍏ョ紪鐮佽〃锛夛紝涓や唤涓嶅悓鏍″噯鐨?dlc
   杈撳嚭**閫愬瓧鑺傜浉鍚?*鈥斺€擯C 涓婄畻鍑虹殑 KL 鍏跺疄鍙槸鏉冮噸閲忓寲璇樊锛涙牎鍑嗗彧鍦?   int8 杈圭晫鐢熸晥锛?*蹇呴』涓婄湡鏈?*锛?3. **绾湡瀹炴牎鍑嗕細璁?tflite 鍑?3 涓?scale鈮?e-12 鐨勭梾鎬佸紶閲?*锛堢湡瀹炲眬闈笅鏌愪簺
   涓棿閲忚繎浼兼亽瀹氣啋闆跺尯闂达級锛宒elegate 鍘熺敓宕╂簝锛?*娣峰悎鏍″噯锛?0 鐪熷疄 + 12 鍚堟垚锛?   褰掗浂鍧?scale**锛堝悎鎴愭牱鏈粰姝诲紶閲忓厹搴曞尯闂达級锛孮NN 璺緞鎭㈠ 9 nnEval/s銆?   dlc 渚х殑 `snpe-dlc-quant` 瀵瑰悓鏍锋暟鎹棤姝ら棶棰橈紙鐪熷疄鏍″噯鐩存帴鍙敤锛夈€?
**杈撳叆椤哄簭鎸?dlc 澹版槑搴忥紝涓嶈兘鍑粡楠?*锛氬悓鏍锋槸鎴戜滑鑷繁鐨?ONNX锛?1b 鐨?dlc 澹版槑
`Spatial, Global, Mask`锛?0b 鐨勫０鏄?`Mask, Spatial, Global`锛堥『搴忛敊浜嗕細鎶?`populateInputTensorFromFiles failed ... index N`锛夈€備互 `qairt-dlc-info` 鐨?`Input Name` 琛ㄤ负鍑嗭紝瀵瑰簲 `make_calibration.py --order`銆?
tflite 渚?PC 楠岃瘉涔熻俯鍧戯細Windows TF 瑙ｉ噴鍣ㄥ姞杞借閲忓寲妯″瀷鍘熺敓宕╂簝
锛?xC0000354锛孹NNPACK/鍙傝€冪畻瀛愰兘鐐革級锛岄噺鍖栧弬鏁板彧鑳界敤 flatbuffer schema 鐩存帴
瑙ｆ瀽妫€鏌モ€斺€旇澶囦笂 QNN 璺緞杩愯姝ｅ父锛屽睘骞冲彴宸紓銆?
### rope/qkv 鏀瑰啓鎶婂浘缁撴瀯鍋氬埌涓庡弬鑰冨畬鍏ㄤ竴鑷达紝浣嗛€熷害浠嶆槸 10锛氭牴鍥犳槸 runlist

鎸夊弬鑰?dlc 鐨勫疄闄呯粨鏋勬敼鍐欐垜浠殑 ONNX 鍥撅紙涓や釜 pass锛屽潎鍦?`scripts/` 涔嬪鐨勬湰杞复鏃惰剼鏈噷楠岃瘉锛夛細

1. **rope 鐩搁偦瀵逛氦鎹?*锛歚Gather(axis, [1,0,3,2,...])` 鈫?绮剧‘鐨?*缃崲鐭╅樀
   MatMul**锛?/1 鐭╅樀锛岄€愭瘮鐗圭瓑浠凤紝宸查獙璇?`max|d|=0`锛夈€傚弬鑰冪敤鐨勬槸
   `Transpose+Conv2d` 褰㈠紡锛屾墍浠ユ渶缁堟敼涓?**NHWC 涓?Transpose鈫?x1 Conv(32脳32
   缃崲鏍?鈫扵ranspose**锛屼笌鍙傝€冮€愮畻瀛愪竴鑷淬€?2. **q/k/v 涓夋姇褰辫瀺鍚?*锛氭垜浠瘡鍧楁湁 `MatMul(Wq)/MatMul(Wk)/MatMul(Wv)` 涓夋
   GEMM锛?9 涓級锛屽弬鑰冩槸**涓€涓?361鈫?152 鐨?FC + Split**銆傝瀺鍚堝悗
   `[x]@[Wq|Wk|Wv]` 绛変环锛堟棤 bias锛岄€愭瘮鐗圭浉绛夛級锛孲plit 鏄厤璐硅鍥俱€?
鏀瑰啓鍚庣畻瀛愮洿鏂瑰浘涓庡弬鑰?*瀹屽叏涓€鑷?*锛?
| op | 鍙傝€?| 鎴戜滑锛坮ope-conv + qkv锛?|
| --- | --- | --- |
| Reshape | 474 | **474** |
| Transpose | 232 | **232** |
| FullyConnected | 187 | **187** |
| Conv2d | 79 | **79** |
| MatMul | 66 | **66** |
| RmsNorm / Softmax / Split / ElementWiseNeuron | 66/33/33/61 | **66/33/33/61** |
| Eltwise_Binary | 624 | 658 |
| 鎬昏 | 1862 | 1896 |

**浣嗛€熷害娌″彉锛堜粛 ~10锛?*銆備簬鏄浆鍚?HTP 缂栬瘧浜х墿鏈韩锛岀敤鎴戜滑鐨勫紩鎿庡紑
`KATAGO_SNPE_LOGLEVEL=4` 鎶?`finalize_runlist`锛?
| | 鍙傝€?dlc | 鎴戜滑鐨?dlc |
| --- | --- | --- |
| in_runlist | **67,026** | **525,549** |
| runlist 涓婚」 | 40,651 | 282,925 |
| vec 椤?| 24,797 | 33,119 |
| pending_dummy_ops | 3,000 | 20,202 |
| target ops | 1298 | 1285 |

**绠楀瓙鏁板嚑涔庣浉鍚岋紝浣嗘垜浠殑 DSP 鎸囦护鏁板 7.8 鍊嶃€乨ummy(瀵归綈/濉厖)鎿嶄綔澶?6.7 鍊嶃€?* 杩欏氨鏄?2 鍊嶅鎬ц兘宸窛鐨勭湡姝ｆ潵婧愨€斺€斾笉鏄浘缁撴瀯锛岃€屾槸**鍚屼竴浠界畻瀛愬浘
鍦?HTP 涓婅缂栬瘧鎴愪簡 7 鍊嶅啑浣欑殑鎸囦护娴?*锛堝ぇ閲?DMA/瀵归綈鎼繍锛夈€侼CHW 瀵煎嚭鍚屾牱
鏄?523K锛屼笌甯冨眬鏃犲叧锛沗remote-weight rewrite` 涓よ竟閮芥槸 0 鍊欓€夛紱涓や晶 DSP 渚?runtime options 閫愰」鐩稿悓銆?
**椤哄甫绾犳涓や釜娴嬮噺闄烽槺锛堥兘褰卞搷杩囩粨璁猴級**锛?- `SNPE time:` 鐨?execute/total 鍚?*澶氱嚎绋嬫帓闃熺瓑寰?*锛屾瘮鐪熷疄姣忚鑰楁椂楂?4-7 鍊?  锛?8 娆¤皟鐢ㄥ搴?103 琛岋紝涓庣鍒扮瀹屽叏鍚诲悎锛屼絾鍒嗛」鑰楁椂涓嶅彲鍔犳€伙級銆?*鍙湁绔埌绔?  rows/s 鍙俊**銆?- 11b 鐨勫瓨鏍瑰繀椤诲甫绗?瀛楁锛? 涓緭鍑?*鑺傜偣鍚?*锛夛紝鍚﹀垯 `SetOutputLayers` 琚烦杩囥€?  鍙毚闇?1 涓緭鍑猴紝娴嬪嚭鏉ョ殑閫熷害涓庡弬鑰冿紙5 杈撳嚭锛変笉鍙瘮銆?
涓嬩竴姝ワ紙宸插畾浣嶆柟鍚戯級锛氳杞崲鍣ㄤ骇鍑轰笌鍙傝€冨悓绛夎川閲忕殑 HTP 鍥锯€斺€斿€欓€夊寘鎷绾?`snpe-dlc-graph-prepare`锛坄--htp_cached_weights` / `--enable_reference_weight_sharing`锛?宸茶兘鎴愬姛鐢熸垚甯?SM8550 cache 鐨?dlc锛屽緟鎺ョ嚎楠岃瘉锛変互鍙婂姣?2.39 绯昏浆鎹㈠櫒鐨勫浘閲嶅啓銆?
### 鍚庣画楠岃瘉锛氭潈閲嶅凡閫愬瓧鑺傚榻愶紝runlist 宸窛浠嶅湪锛堢摱棰堥攣瀹氬湪 HTP 缂栬瘧灞傦級

椤虹潃 runlist 绾跨储鍙堝仛浜嗕笁浠朵簨锛岀粨璁烘槸鎶?鍥?杩欎竴灞傚交搴曟帓闄や簡锛?
1. **鏉冮噸鍘婚噸**锛歞umponnx 缁欐瘡涓?attention 鍧楃殑 q/k 鍚勫瓨涓€浠?`ropecos` /
   `ropesinsigned`锛孫NNX 閲?1026 涓?initializer 鍙湁 504 涓笉鍚岋紙36.6MB 绾噸澶嶏紱
   杞崲鍣ㄧ殑 `--enable_tensor_deduplication` 骞朵笉鍚堝苟瀹冧滑锛夈€傜敤鎸夊唴瀹?hash 鐨?   ONNX 鍘婚噸 pass 鍚堝苟鍚庨噸鏂拌浆鎹細

   | | dlc 鎬诲ぇ灏?| model.params.bin |
   | --- | --- | --- |
   | 鍙傝€?| 160.6 MB | **159.2 MB** |
   | 鎴戜滑锛堝幓閲嶅墠锛?| 178.9 MB | 177.5 MB |
   | 鎴戜滑锛堝幓閲嶅悗锛?| **160.6 MB** | **159.2 MB** |

   **涓庡弬鑰冮€愬瓧鑺傚悓瑙勬牸銆?* 浣?runlist 浠嶆槸 523,800锛堝弬鑰?67,026锛夛紝寮曟搸绔疄娴?   浠嶆槸 9.6 rows/s锛堝弬鑰?22锛夆€斺€?*鏉冮噸浣撶Н涓嶆槸鍘熷洜**銆?
2. **绾?dlc 鎺ㄧ悊瀵规瘮**锛坄snpe-net-run --use_dsp`锛屽悓涓€杈撳叆閲嶅 N 娆★紝缁曞紑鎴戜滑鐨?   寮曟搸锛夛細鍙傝€?750 ms/琛岋紝鎴戜滑鍘婚噸鍚?1200 ms/琛岋紙1.6脳锛涘幓閲嶅墠鍚屽彛寰勪负 3.2脳锛?   璇存槑鍘婚噸纭疄鐪佷簡 DDR 娴侀噺锛屼絾娌¤Е鍙婁富鍥狅級銆?
3. **宸叉帓闄ょ殑鍏朵粬鏂瑰悜**锛?.40 杞崲鍣紙宕╁湪 `ReduceOp::canonicalizeOp`锛?   axes 璇绘垚鍨冨溇鍊硷紝杩欐槸 2.40 鑷韩 bug锛涙兂闄嶅埌 opset11 缁曡繃涔熻
   `No Adapter From Version 18 for Split` 鎸′綇锛夈€乣snpe-dlc-graph-prepare` 鐨?   offline cache锛堢敓鎴愭垚鍔熶絾 FCB dlc 鍙毚闇?1 涓緭鍑猴紝闇€瑕侀澶栨帴绾匡級銆?   `enable_tensor_deduplication`锛堟棤鏁堬級銆佸竷灞€ NCHW/NHWC锛坮unlist 鐩稿悓锛夈€?
**缁撹锛堟绾垮埌姝ゅ綊妗ｏ級**锛?1b fp16 鍦?SNPE 涓?9.6 rows/s锛? 杈撳嚭銆佽惤瀛愭甯革級锛?鍙傝€?dlc 鍚屾満 22 rows/s銆傚浘缁撴瀯銆佹潈閲嶉€愬瓧鑺備綋绉€佺畻瀛愭暟銆佽繍琛屾椂閫夐」銆佺簿搴︽牸寮?**鍏ㄩ儴宸插榻?*锛屽敮涓€鏈В鐨勫樊寮傛槸 HTP 鎶婂悓涓€浠界畻瀛愬浘缂栬瘧鎴愪簡 **7.8 鍊嶇殑鎸囦护娴?*
锛坄in_runlist` 525,549 vs 67,026锛沝ummy 瀵归綈鎿嶄綔 20,202 vs 3,000锛夈€傝繖鍙彲鑳戒粠
杞崲鍣?缂栬瘧鍣ㄤ竴渚цВ鍐筹紙2.39 绯诲伐鍏枫€佹垨姝ｇ‘鎺ョ嚎鐨勭绾?prepare + cache锛夛紝涓嶆槸
鍥句笂杩樿兘鍐嶄紭鍖栫殑涓滆タ鈥斺€擿ir_optimizer` 涓夋。銆乸er-channel銆乪ncoding-opts銆?tensor dedup銆丯CHW/NHWC銆?.40/2.51 杞崲鍣ㄩ兘宸查€愪釜璇曡繃銆?
**鍥犳鐢熶骇璺嚎瀹氫负 int8**锛?0b + 鐪熷疄灞€闈㈡牎鍑?= **942 nnEval/s**锛屼笌 QNN 鍙傝€?锛?098锛夊樊 1.17脳锛岀簿搴﹀凡瀹炴祴锛堥€夌偣涓€鑷寸巼 92%锛夈€俧p16 杩欐潯绾夸繚鐣欎负璁板綍锛岀瓑
杞崲鍣ㄤ晶鐨勭獊鐮村啀鑰冭檻銆?
### 鍥剧殑杈撳叆杈撳嚭濂戠害鏈変袱绉嶏紙**鎹㈡ā鍨嬪墠鍏堣娓呮鏄摢涓€绉?*锛?
瀵煎嚭鍣ㄤ笉鍚岋紝浜у嚭鐨勫浘濂戠害灏变笉鍚屻€傚紩鎿庢寜褰㈢姸 + 寮犻噺鍚嶈锛岃涓嶅嚭浼?*鎷掔粷鍔犺浇**鑰屼笉鏄竻闆讹細

| 鏉ユ簮 | 杈撳叆 | `maskSum` 浠庡摢鏉?|
| --- | --- | --- |
| KataGo 瀹樻柟 `dumponnx` | `InputSpatial` + `InputGlobal` + `InputMask`锛? 涓級 | 鍥惧唴 `Sqrt`/`ReduceSum`/`Div` 鑷繁绠?|
| BadukAI 閭ｆ杞崲 | spatial + 鍏ㄥ眬宓屽叆(`cTrunk`) + 涓や釜 1 鍏冪礌鏍囬噺锛? 涓級 | 澶栭儴鍠?`sqrt(危mask)`銆乣1/危mask` |

`InputMask` 绛変簬 `InputSpatial` 绗?0 閫氶亾锛?*涓嶆槸搴熷純杈撳叆**锛?0b 涓婅 101 涓妭鐐规秷璐癸級銆?涓や釜鏍囬噺 shape 閮芥槸 `[1]`锛屽舰鐘跺垎涓嶅紑鈥斺€斿紩鎿庢寜**閲忓寲 scale** 鍖哄垎锛坄sqrt(危)` 閲忕骇 ~19銆乣1/危` ~0.003锛?鏍囧畾鍑虹殑 scale 宸嚑涓暟閲忕骇锛夛紝float32 鍥炬墠閫€鍥炶妭鐐瑰悕銆?
## 璁稿彲

涓婃父 KataGo 涓?MIT锛圕opyright 2025 David J Wu锛夛紝瑙?[`LICENSE`](LICENSE) 涓?[`CONTRIBUTORS`](CONTRIBUTORS)銆?鏈粨搴撴柊澧炰唬鐮佸悓鏍烽噰鐢?MIT銆?
TFLite锛坄libtensorflowlite.so`锛変负 Apache-2.0锛岃繍琛屾湡 `dlopen`锛屼粨搴撲笉鍒嗗彂銆?楂橀€氳繍琛屽簱锛坄libSNPE.so`銆乣libQnn*.so`銆乣libhta_*`銆丼kel锛変负涓撴湁锛?**涓嶅緱闅忔湰浠撳簱鎴栨瀯寤轰骇鐗╁啀鍒嗗彂**锛屾潵婧愪笌鑾峰彇鏂瑰紡瑙佷笂涓€鑺傘€?
## 纭欢

| 鍚庣 | 杩愯鏃?| 鐩爣璁惧 |
| --- | --- | --- |
| TFLite + QNN | Qualcomm AI Runtime锛圦NN HTP锛?| Snapdragon 8 绯伙紙8 Elite 宸插垪涓虹洰鏍囷級 |
| SNPE | SNPE 2.x + HTP v73 Skel | SM8550 / HTP v73 |
| Eigen | 鏃狅紙绾?CPU锛?| 鍏ㄩ儴 |

鍏朵粬 SoC锛圡ediaTek / Exynos锛夊綋鍓嶄笉鍦ㄨ寖鍥村唴銆