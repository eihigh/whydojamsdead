# whydojamsdead

**「game jam は遊ばれないことで死んでいく」**という仮説を、itch.io の公開データで検証する。

この主張はそのままでは検証できない。「遊ばれた」も「死んだ」も観測できないからだ。両方を測定可能な代理変数に落とし、出てきた関連を信じる前に壊しにかかる。

## リセットについて

このリポジトリは一度分析をリセットした。初期の分析（記述的クロス集計、手作りの閾値による六類型、ナラティブ主導の第1〜3パス）は恣意的な設計判断を積み重ねており、その上に結論を継ぎ足す形になっていた。モデルベースの手法（GMM/HDBSCAN クラスタリング、離散時間ハザード）を導入した時点で、**旧来の記述・結論・分析コードを一旦すべて破棄し、データパイプラインとモデルベースの手法だけを残した**。今後はこの土台の上に、複数の切り口で高度な分析を適用し直す。

旧分析と旧レポートは git 履歴（コミット `3234bfe` 以前）から参照できる。旧結論はいずれも本 README から削除されており、**現時点で確定した結論はない**。

## データ

すべて公開・認証不要。`entries.json` / `results.json` は非公開エンドポイントだが、itch のスタッフがスクリプトからの利用を問題ないと公言している（ただしスキーマは保証しないと明言）ので、パーサは形を仮定せず fail soft にしてある。`robots.txt` は `/jam*` を禁止していない。リクエストは1秒間隔に直列化し、User-Agent に連絡先を入れ、全レスポンスをディスクにキャッシュする。

| ソース | 取れるもの |
|---|---|
| `/jams/past?page=N`（約420ページ） | slug、タイトル、ホストアカウント、終了日、参加者数、投稿数、ランク有無 |
| `/jam/{slug}` | 数値 jam id、開始 / 提出締切 / 投票終了日 |
| `/jam/{id}/entries.json` | 投稿ごとの作者ID、created_at、`rating_count`、`coolness` |
| `/jam/{id}/results.json` | 順位、評価軸別スコア、評価数 |

列を信じる前に知っておくべきこと:

- リスティングの数値は約10k超で丸められる（`37k`）ので、`joined` は上限域で有効数字2桁。`submissions` は実用域では正確。両方に `*_approx` フラグがある。
- `results.json` は同じジャムで `entries.json` **より多く**行を返しうる。結合は必ず `game_id` で行うこと。
- **`ranked=1` でも参加者投票がないジャムがある。** ホスト/審査員が審査するジャムには評価キューが存在せず、全作品が `rating_count=0` になる。除外しないと「全員が誰にも遊ばれなかった」という偽の証拠として集計に入る。`has_voting` 列で必ず除外すること。

収集状況: 15,425ジャム、2,676エディションの指標、224,658投稿、168,286行の作者パネル、キャッシュ94MB。

## 測定

素朴な「1作あたり評価数」はジャムをまたいで比較できない。参加者が評価する本数はジャムの規模によらず10本前後なので、小さいジャムでは1作あたり評価数がジャム自身のサイズに頭打ちされ、大きいジャムでは `density` が「作品が大量に存在する」以上の意味を持たない。

プールできる指標:

```
given        = coolness総和 / 投稿数         # 平均的参加者が評価した本数
effort_ratio = given / min(n-1, TYPICAL_EFFORT)
cohort_ratio = given / 同年・同規模帯エディションの given 中央値
```

`cohort_ratio` が主指標。同年・同規模のジャムを基準にするので再標本化に対して安定で、「評価が減った」を「比較可能なジャムに対して落ちたのか、一緒に落ちたのか」に変換する。エディションごとに他に計算するもの: `closure`（評価のうちジャム内部から来た割合）、`zero_share`、`p10`、注目の `gini`。

シリーズレベルの中立特徴量は `jamdata/features.py` の `venue_rows` に一本化してある（`vet` / `ext` / `ret` / `Nout` / 対数変換群 / `dead`）。分析モジュールはすべてここを入口にする。

## 標本設計

`select_sample.py` が2つの枠を作る。どちらも未ランクジャムと、スナップショットから `--settle-days`（60日）以内に終了したジャムを除外する。後者は重要で、**投票期間中のジャムを含めると近年ほど評価が少ないという人工的トレンドが捏造される**。

| 枠 | 対象 | コスト |
|---|---|---|
| `--mode series --min-editions 4` | 2,336ジャム（223シリーズ） | 約4時間 |
| `--mode baseline --per-cell 12` | 605ジャム（年×規模で層化） | 約30分 |

ベースラインは必須。これがなければ個別ジャムの低下には何の意味もない。

## パイプライン

収集と派生テーブル構築は標準ライブラリのみ、依存なし。全段レジューム可能でキャッシュを読み直す。

```bash
python3 -m jamdata.scrape_jam_list                         # -> data/jams.csv
python3 -m jamdata.build_series --snapshot 2026-08-16      # -> data/series.csv, data/editions.csv

python3 -m jamdata.select_sample --mode baseline --per-cell 12 --out data/sample_baseline.txt
python3 -m jamdata.scrape_jam_pages --slug-file data/sample_baseline.txt --min-submissions 0
python3 -m jamdata.scrape_entries                          # -> data/entries.csv, data/results.csv

python3 -m jamdata.rating_metrics                          # -> data/edition_metrics.csv
python3 -m jamdata.build_panel                             # -> data/panel.csv
python3 -m jamdata.growth                                  # -> data/growth.csv
python3 -m jamdata.flows                                   # -> data/flows.csv, data/equilibrium.csv
```

シリーズ枠を一括で回すなら `./run_series_frame.sh`。

## 分析

モデルベースの手法は `jamdata/models.py`（`pip install numpy scipy scikit-learn pandas statsmodels` が必要）:

```bash
python3 -m jamdata.models clusters   # 会場(シリーズ)の教師なし構造検査: GMM(BIC)・Ward・HDBSCAN
python3 -m jamdata.models hazard     # 離散時間ハザード(統制付きロジット・シリーズでクラスタ頑健SE)
python3 -m jamdata.models people     # 作者の教師なしクラスタリング + 継続率プロファイル
python3 -m jamdata.models dyads      # 作者×シリーズ関係のクラスタリング + 生存との関連

python3 -m jamdata.dynamics tvhazard # 時変共変量ハザード: Mundlak分解で「水準」と「シリーズ内変化」を分離
python3 -m jamdata.dynamics cases    # 事例検証: 個別シリーズのハザード経路と前兆あり/なしの死の分解

python3 -m jamdata.trajectory shapes # 生涯曲線の形状: 関数的PCA + GMM/HDBSCAN、形状が死を予測するかのロジット
python3 -m jamdata.trajectory cases  # 事例検証: 代表シリーズの形状クラスタ・PCスコア・曲線

python3 -m jamdata.network embed     # 共有観客の幾何: シリーズ×作者のSVD埋め込み・コミュニティ・孤立度ロジット
python3 -m jamdata.network migrate   # 行動的検証: 死んだシリーズの作者は埋め込み近傍へ移住するか(リフト)
python3 -m jamdata.network cases     # 事例検証: 代表会場の正確コサイン近傍と共有作者数

python3 -m jamdata.predict auc       # 死の予測可能性: 前半特徴のみ・OOF AUC・特徴集合比較・アブレーション
python3 -m jamdata.predict cases     # 事例検証: OOF予測の意外な事例(高リスク生存・低リスク死亡)

python3 -m jamdata.hosts portfolio   # 主催者軸(標準ライブラリのみ): 共死の層化置換検定・死のタイミング・撤退vs剪定
python3 -m jamdata.hosts cases       # 事例検証: 名前つき主催者ポートフォリオの分解

python3 -m jamdata.authors exithazard # 作者の生態系離脱ハザード: 展開平均分解(経験とサプライズ)+ Mundlak比較
python3 -m jamdata.authors cases      # 水準横断検証: 作者モデルの会場集計 vs 会場の実測定着率

python3 -m jamdata.ecosystem flows   # 会場間フロー: 回廊リフト・玄関口・終着駅・経験者の純輸出入
python3 -m jamdata.ecosystem cases   # 事例検証: 代表会場の流入元・流出先と滞在/移動/離脱の分解

python3 -m jamdata.adoption fit      # 関係の成立: 初訪問体験→再訪の会場固定効果ロジット(機会条件つき)
python3 -m jamdata.adoption cases    # 事例検証: 会場別の初回転換率と歓迎勾配(recv四分位差)

python3 -m jamdata.strategies space  # 生存戦略の類型: フロー8特徴の GMM/HDBSCAN と持続性プロファイル
python3 -m jamdata.strategies cases  # 事例検証: 代表会場の戦略割り当てとフロー行

python3 -m jamdata.alumni account    # 玄関口の会計: デビューコホートの2年標準化キャリア価値と行き先
python3 -m jamdata.alumni cases      # 事例検証: 名前つき会場の卒業生の運命と受益者リフト

python3 -m jamdata.tribes detect     # 部族検出: 回廊グラフの Louvain 分割と部族別人口動態
python3 -m jamdata.tribes flows      # 部族間流動: 部族×部族の移動量・リフト・純交換・移動時キャリア段階
python3 -m jamdata.tribes cases      # 事例検証: 既知ニッチ(東方・作曲・FOSS等)の部族配置

python3 -m jamdata.succession census # 継承の全数調査: 死後730日の観客の行き先を継続/再興/吸収/離散に分類
python3 -m jamdata.succession cases  # 事例検証: リフト順の継承ランキングと最大の離散

python3 -m jamdata.careers arc       # キャリアの弧: 全数センサス・段階曲線・ホーム形成時期・終わり方
python3 -m jamdata.careers cases     # 事例検証: 実在の全キャリア系列(最長・定住者・遊牧民・孤島コア)
```

## 到達点(暫定・すべてモデルベース、上のコマンドで再現可能)

リセット後の6サイクル(新しい切り口 → 個別事例で検証)の現在地。確定ではなく、次の切り口で壊しにいく対象。

1. **死は「水準」であって「衰え」ではない。** 時変ハザードの Mundlak 分解で、定着率の水準は効く(OR 0.717/+10pt)がシリーズ内の低下は効かない。生涯曲線の形状も無構造(HDBSCAN 100%ノイズ)で死を予測しない — feedback quest は自己最大の回で死んだ。
2. **唯一の目に見える前兆は開催間隔の伸び。** 自分の平常より遅れた回はハザード5.6倍(p=0.005)。ただし前兆つきの死は29%で、50%は平常ハザードのまま「冷たく」死ぬ。
3. **死の大半は初期観測量から見えない。** 前半特徴のみの OOF AUC は 0.70 が天井、うちケイデンス成分は検出アーティファクトを含むため正味は 0.63 程度。モデルは健全な高頻度ジャム(Trijam、Godot Wild)を死ぬと誤断する。
4. **観客プールの幾何は実在するが、孤立は死なせない。** 死んだシリーズの作者は埋め込み近傍へ中央値リフト4.1で移住(92%でリフト>1)。だが接続度は統制下で限界的(p=0.055)。Ebitengine は真の孤島(最大 cos 0.01)なのに生きている。
5. **主催者がもう一つの主役。** ポートフォリオは運命を共有する(一致64% vs 帰無55%、p=0.03)が、超過分は共生存から来る。同一主催者の複数シリーズが死ぬときは時間的に固まる(90日以内 24% vs 期待7%)。死の51%は主催者の完全撤退、49%は継続主催者による剪定(beregon 型の庭師)。
6. **個人レベルでは「遊ばれる」も「遊ぶ」も残留させる。** 作者離脱ハザード(過去のみの展開分解)で、経験対比のサプライズも経験水準も全て保護的(OR 0.54〜0.77)。ただし会場への定着と生態系への残留は直交する(ρ ≈ −0.1) — GMTK は生態系の終着駅でありながら最も戻られる会場。

7. **生態系の道路はアイデンティティに沿って走る。** 会場間フローの回廊リフト最上位はニッチ網(ウクライナVN 1240、東方 pride↔fan 双方向 311-332、作曲ジャム群 ~200)と主催者ファミリー(themed horror→rpg maker horror 111)。巨大会場同士はリフト≈1 — それが「共有プール」の実体。「初心者向け」を掲げる会場は経験者の純輸出者(=学校)。
8. **初訪問の歓迎は会場内の差を動かし、会場間の差を動かさない。** 会場固定効果下で初回に遊ばれた度合いは再訪 OR 1.48(遊んだ度合いは 2.73)。だが転換率の会場間差(Godot Wild 33% vs scream jam 4%)は歓迎勾配では説明されず、弱い会場は称賛された初訪問者すら失う。
9. **生存戦略は「人を保つ」か「人を借りるか」。** フロー8特徴の類型で、存命率が高いのは大型年次(93%)とクラブ育成型(82%、stay 30%・転換25%、唯一成長)と深い部族(80%、stay 46%)。死屋敷は「漏れる玄関口」(デビュー66%・純輸出・存命27%)。同じ大型年次でも戻る核を持たない scream jam(stay 1%)は死んだ。

10. **玄関口は学校ではなく回転ドア、学校は個体、会場は転生する。** デビューコホートの2年標準化会計で、「漏れる玄関口」類型の収量は最低(0.56、一発限り70%)。本物の学校は個体(blackthornprod 収量0.95・保持3%)で、死んだ ScoreSpace も0.84を輸出していた。継承も観測: caveware::scream jam(死亡)の卒業生は screamzone の後継 scream jam へリフト18.8 — シリーズの死は institution の死ではない。
11. **生態系は1つのプールと縁の部族に分かれ、部族の人口動態が運命を分ける。** 回廊グラフの Louvain(モジュラリティ0.134 — プール優位)で、プールは4大クラスタ(存命47〜76%)、縁の飛地は二極化: フランコフォン(gamecodeur)とトルコ語圏は崩壊(trend≈0.1・存命0%)、スペイン語IF(ectocomp)6.4倍・NSFW 4.8倍・東方2.1倍(存命100%・自給31%)。言語飛地は英語圏プールに接続しない閉端(一発限り80〜92%)。

12. **部族間の交換はほぼ均衡した双方向で、コンベアベルトではない。** 玄関口系↔職人系は8,032人が行き交って純差+42(0.5%)。移動時のキャリア段階は全回廊で中央値2回目 — 「プールで育って職人系へ卒業」は起きていない。職人系は新規の51%を自前で徴募する。純流入が立つのは成長部族(ツールベンダー・作曲)への緩やかな流れと、崩壊部族(butterscotch/GDL)からプールへの大量出血(交換の50%)だけ。
13. **継承はアイデンティティに宿る。** 死後730日の全数調査(78件)で、40%に後継(リフト≥5・10件以上の受け入れ)がある: 同一主催者の継続8%・別主催者の再興5%・既存会場による吸収27%、残り60%は離散。名前ごと再興されるのはニッチ(nsfw minijam 捕捉61%、3d modelling jam 74%、gamecodeur 77%、scream jam)で、汎用大衆会場(ScoreSpace 離散685件、black and white jam、benbonk)はプールに溶ける。会場は使い捨ての器で、持続する単位はアイデンティティ。

14. **キャリアは「探索→定住」ではなく「着地→そのままホーム」。** 全作者12.5万人の通し系列で、one-shot 67%・ロイヤリスト8%・ホーム持ち放浪者9%・純遊牧民16%。ホーム持ちの85%は2回目までに(94%は3回目までに)最終的なホームへ到達済み — ホームは探して見つけるものではなく、ほぼ出発点。探索率は68%→34%へ単調減衰、離脱率は62%→13%へ低下し、キャリアの58%はホームで終わる(ホーム離脱後のコーダは中央値0)。人は旅先ではなく家で消える。

方法上の教訓もコードに残した: 全平均 Mundlak の将来リーク(authors.py)、SVD 低ランク近傍の幻覚(network.py)、死亡判定の検出速度バイアス(trajectory.py の警告)、一回きり会場の見かけ上の転換率ゼロ(adoption.py の機会条件)、キャリア窓のケイデンスバイアス(alumni.py)。

## 比喩の辞書 — 各用語のデータ上の定義

到達点の記述は比喩を多用している。すべて測定に還元できる。以下、**比喩 → 定義(変数・出所・代表値)**。

### 生態系の地理

- **移動(move)** — 同一作者の連続する2出現が異なるシリーズであること。`ecosystem.build_edges` が全出現(224,658件)を デビュー/滞在/移動/離脱 の辺に分解する。観測可能性: 離脱はスナップショットの450日以上前の出現のみ判定。
- **回廊(corridor)** — 会場ペア間の移動数が独立帰無(`期待 = 出移動×入移動/総移動`)の何倍あるかのリフト。`ecosystem flows` で移動数20以上のペアのみ報告。ニッチ回廊はリフト数百(ウクライナVN 1240、東方 pride↔fan 311〜332)。
- **プール(pool)** — 巨大会場間のリフトが ≈1 である状態そのもの。GMTK↔Brackeys↔Mini Jam 間の大量の移動は独立帰無の予測どおりで、特別な結びつきではなく「共通の人材市場」を意味する。
- **部族(tribe)** — 回廊グラフ(移動5件以上の辺、316会場)の Louvain コミュニティ(`tribes detect`)。モジュラリティの帰無は次数配置モデルなので、会場の規模ではなく「規模から期待される以上の往来」で切れる。全体モジュラリティは0.134と低く、生態系の大部分は1つのプール — 部族は縁に立つ。
  - 部族の**自給率(internal)** = その部族の会場が関与する移動のうち部族内で完結する割合(東方 31%、gamecodeur 43%)。
  - 部族の**人口趨勢(trend)** = 出現数/年の 2023–26 vs 2019–22 比(スペイン語IF 6.4、フランコフォン 0.09)。
- **言語飛地(language enclave)** — 非英語圏ローカルジャムの部族・会場。定義上は他と同じ部族だが、一発限り率(後述)80〜92%と英語圏プールへの回廊の欠如で特徴づけられる。注意: フレームが彼らの言語圏の外側活動を標本化していない可能性を含む。
- **島(island)** — 会場×作者の TF-IDF 行列の正確コサイン類似度(`network.py`; 共有作者がいなければ必ず0)が全会場に対しほぼ0の会場。Ebitengine は最大0.01。SVD埋め込みではなく正確コサインで判定する(埋め込みは共有作者0でも高類似を捏造しうる)。

### 会場の役割(フローの形)

いずれも `ecosystem.venue_stats` の3分解 — 到着に占めるフレーム初出現の割合 **debut_share**、次の一歩の行き先 **stay/move/exit_share** — と派生指標による。

- **玄関口(gateway)** — debut_share が高い会場。GMTK 56%(デビュー数では圧倒的で2.9万人)。
- **回転ドア(revolving door / turnstile)** — 玄関口でありながら離脱も高い会場。GMTK は debut 56% かつ exit 50%。`alumni.py` では**一発限り率(one-shot)** = デビュー後730日以内にどの会場にも再出現しない作者の割合として測る(GMTK 66%、言語ローカルジャム 80〜92%)。
- **学校(school)** — 経験者の純輸出者。`net_bal = (流入移動 − 流出移動)/(流入+流出)` が負(beginners circle −0.30)、または `alumni account` で**収量(yield)** = デビュー1人あたり730日内の後続出現数が高いのに**自家保持(keep_share)** = そのうちデビュー会場に戻った割合が低い会場(blackthornprod 収量0.95・保持3%)。
- **クラブ(club)** — debut が低く stay が高く exit が低い会場。Trijam: debut 32% / stay 37% / exit 30%。
- **通過駅(pass-through)** — stay が極小で move が大きい会場。ScoreSpace: stay 4% / move 50%。
- **終着駅(terminal)** — exit_share が高い会場(観測可能な次の一歩の過半がフレーム退出)。leap motion 3d jam 88%。

### 生存戦略の類型(`strategies space` の GMM 8特徴クラスタ)

特徴量: debut/stay/exit_share、初回転換率 conv(後述)、定着率 ret、net_bal、log規模、logケイデンス。HDBSCAN はここでも81%ノイズ — 類型は「連続体の解釈領域」であって自然クラスタではない。

- **大型年次(big annual)** — 規模中央値172・間隔364日の類型。存命93%。
- **クラブ育成型(club builder)** — stay 30%・conv 25% の類型。存命82%、唯一成長(+0.06)。Godot Wild、Mini Jam、OST composing。
- **深い部族(deep tribe)** — stay 46%・conv 38% の少数類型。存命80%だが縮小(−0.29)。東方、gamecodeur。
- **トレッドミル(treadmill)** — 間隔中央値7日の高頻度類型。存命40%。Trijam が生き残り代表。
- **漏れる玄関口(leaky gateway)** — debut 66%・net_bal −0.19・conv 14% の類型。存命27%。
- **観客を借りる(renting the crowd)** — 類型ではなく個体の形容。大型年次類型に属しながら stay 1%・conv 4% と「戻る核」を欠いた scream jam(死亡)を指す。

### 死の様態(`dynamics cases`)

- **前兆(precursor)** — 最終遷移の予測ハザードがそのシリーズ自身の中央値の1.5倍以上だった死。84件中29%。
- **冷たい死(cold death)** — 同比が1.0倍以下、つまり自分の平常リスクのまま止まった死。50%(最終/中央値比の中央値は1.01)。ここでの「ハザード」は時変共変量ロジット(Mundlak分解)の当てはめ値。

### 主催者(`hosts portfolio` / `cases`、単位は series.csv の series_id 接頭辞)

- **完全撤退(full exit)** — 死んだシリーズのうち `host_other_jams_after == 0`(その主催者が以後itch上で何も主催していない)もの。死の51%。
- **剪定(pruning)** — `host_other_jams_after > 0` のまま特定シリーズだけ止めること。死の49%。剪定した主催者の他シリーズは47%が存命。
- **庭師(gardener)** — 剪定を繰り返しながらポートフォリオを維持する主催者の形容。beregon: 8シリーズ中、初期の実験3つを2021–23年に停止、現行5つは全て存命。

### 関係性

- **初回転換率(conv)** — ある会場への初訪問者のうち、その会場に(機会があったとき=会場がその後も開催されたとき)いつか再訪した割合。`adoption.py`、機会条件つき。Godot Wild 33% vs scream jam 4%。
- **歓迎勾配(welcome gradient)** — 初訪問時の被評価数の会場内百分位で四分位に切ったときの、第4四分位と第1四分位の転換率差。GMTK +0.16(24%→40%)。弱転換会場はほぼ0 — 歓迎しても戻らない。
- **ホーム(home-base)** — 作者×シリーズ関係(dyad)のうち訪問2回以上かつ忠誠度(その作者の全出現に占める当該シリーズの割合)0.5以上のもの。`models dyads`。ホーム率は定着率に畳み込まれており、定着統制後の独自情報はない(partial −0.009)。
- **転生・継承(reincarnation / succession)** — 死んだ会場の卒業生が、同名・同テーマ・または同一主催者の後継シリーズへ、輸出市場シェア比リフト≫1で集中移住する現象。caveware::scream jam→screamzone::scream jam(リフト18.8)、community game jam→brackeys jam(同一運営、7.1)。`alumni cases` で観測。

## 既知の弱点

1. **死は推定値。** 中央開催間隔の `k` 倍を超える沈黙による（既定 k=2）。死亡判定を使う分析は k への感度を必ず確認すること。
2. **検出力。** 十分な履歴を持つ死んだシリーズは約100件しかない。
3. **標本枠が漏れる。** 21,000スロットからユニーク15,425。既知のジャムを1件実際に取りこぼした。
4. **`coolness` は代理変数。** itch は「他人を評価すると上がるカルマ」と説明しており、評価本数そのものではない。`given`、`closure`、`cohort_ratio` はすべてこれを継承する。
5. **因果ではない。** 観測データである以上、すべて統制付きの相関。RDD は利用不可（itch の「ランク付けに必要な最低評価数」閾値は実データでは機能していない）。
