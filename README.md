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
```

## 既知の弱点

1. **死は推定値。** 中央開催間隔の `k` 倍を超える沈黙による（既定 k=2）。死亡判定を使う分析は k への感度を必ず確認すること。
2. **検出力。** 十分な履歴を持つ死んだシリーズは約100件しかない。
3. **標本枠が漏れる。** 21,000スロットからユニーク15,425。既知のジャムを1件実際に取りこぼした。
4. **`coolness` は代理変数。** itch は「他人を評価すると上がるカルマ」と説明しており、評価本数そのものではない。`given`、`closure`、`cohort_ratio` はすべてこれを継承する。
5. **因果ではない。** 観測データである以上、すべて統制付きの相関。RDD は利用不可（itch の「ランク付けに必要な最低評価数」閾値は実データでは機能していない）。
