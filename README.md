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
python3 -m jamdata.tribes cases      # 事例検証: 既知ニッチ(東方・作曲・FOSS等)の部族配置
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

方法上の教訓もコードに残した: 全平均 Mundlak の将来リーク(authors.py)、SVD 低ランク近傍の幻覚(network.py)、死亡判定の検出速度バイアス(trajectory.py の警告)、一回きり会場の見かけ上の転換率ゼロ(adoption.py の機会条件)、キャリア窓のケイデンスバイアス(alumni.py)。

## 既知の弱点

1. **死は推定値。** 中央開催間隔の `k` 倍を超える沈黙による（既定 k=2）。死亡判定を使う分析は k への感度を必ず確認すること。
2. **検出力。** 十分な履歴を持つ死んだシリーズは約100件しかない。
3. **標本枠が漏れる。** 21,000スロットからユニーク15,425。既知のジャムを1件実際に取りこぼした。
4. **`coolness` は代理変数。** itch は「他人を評価すると上がるカルマ」と説明しており、評価本数そのものではない。`given`、`closure`、`cohort_ratio` はすべてこれを継承する。
5. **因果ではない。** 観測データである以上、すべて統制付きの相関。RDD は利用不可（itch の「ランク付けに必要な最低評価数」閾値は実データでは機能していない）。
