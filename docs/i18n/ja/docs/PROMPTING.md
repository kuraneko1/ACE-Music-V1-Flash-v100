# ACE Music V1 Flash のプロンプトの書き方

曲の音を伝える**説明（キャプション）**と、セクションタグを付けた**歌詞**を入力します。歌詞は省略できます。`acemusic examples` で、30言語とインスト曲40件を含む200件の例を確認できます。[評価](RESULTS.md)にも使われた例です。作りたい曲に近い例から始めると便利です。

## モデルへの入力

言語モデルに渡される形式は次のとおりです。歌詞の各行は前後の空白が取り除かれます。

```text
# Caption
{your description}

# Lyric
{your lyrics, each line stripped of leading and trailing spaces}
```

まずモデルはテンポ、調、拍子、長さ、言語、説明の要約を含むプランを書きます。次に必要に応じてABC記譜法の楽譜を作り、プランに沿って音楽を生成します。プランは生成中に `acemusic run` で、生成後に `acemusic show ID --json` で確認できます。

説明は必須で、歌詞と合わせて最大4,096文字です。歌詞が空か、`[Intro]` などのタグだけなら歌のないインスト曲になります。

## 説明

聴こえてくる音を文章またはタグの一覧で伝えます。文章で書く例です。

```text
Classic barroom country: bright lead, shuffling drums and upright-style bass walking on the 2 and 4.
Fiddle answers the vocal lines, steel guitar swells in the turnarounds. Male vocals, tight stacked
harmonies on the hook. Energy builds from toe-tap to full line-dance by the final chorus.
```

タグを並べる例です。

```text
Retrowave, punch drums, crunch guitars, female expressive vocal, background voices,
brass orchestra, saxophone solo, electric guitar solo, staccato strings
```

- **ジャンルとスタイル**は「ロック」より「シンセウェーブ」など具体的な語を使います。複数のスタイルも組み合わせられます。
- **歌声**は声域や歌い方、ハーモニーを指定します。インスト曲では説明に `instrumental` と書き、歌詞を空にします。
- **楽器**は主役となる音、**雰囲気**は曲の中での変化、**音作り**は広がりや質感を伝えます。
- **テンポ**を説明に書くと目安になります。正確に指定したい場合は設定欄を使ってください。

例の説明は約30〜600文字で中央値は約350文字です。具体的な1、2文でも十分です。アーティスト名よりも音の特徴で伝え、矛盾する指定を避けます。説明には任意の言語を使えます。例が豊富な英語で説明を書き、歌いたい言語で歌詞を書くと安定します。

## 歌詞

歌詞はセクションごとにまとめ、先頭に角括弧のタグを置きます。

```text
[Intro - Driving Piano Rhythm, Clean Drums]
Hey hey hey hey

[Verse 1 - Male Lead, Tight Bass, Piano Comping]
今天就要出发
鼓点已经敲响

[Pre-Chorus - Guitar Accents, Snare Build]
不用想太多 也不必解释

[Chorus - Full Band, Confident Male Vocals, Bright Guitars]
今天就要出发 让步伐来回答

[Guitar Solo - Electric Guitar, Punch Drums]

[Outro - Piano Fades Out]
```

### セクションタグ

`[Intro]`、`[Verse 1]`、`[Pre-Chorus]`、`[Chorus]`、`[Bridge]`、`[Guitar Solo]`、`[Outro]` などを使います。ハイフンの後に編曲の指示を短く書くと、楽器の入りや歌い手を指定できます。歌詞のないセクションは間奏になります。複数のヴァースには番号を付け、サビは繰り返すたびに歌詞を書いてください。インスト曲でもタグだけで構成を決められます。

```text
[Intro - Talkbox Synth Lead over Filtered Beat]

[Groove A - Driving G-Funk Beat, Rolling Bass]

[Hook - Bright Synth Whistle Lead, Claps]

[Breakdown - Bass and Kick Only]

[Outro - Beat Drops Out, Synth Tail]
```

### 歌詞の行と長さ

約30言語に対応し、言語は歌詞から判定されます。1行に1フレーズを書き、同じセクションでは行の長さをそろえます。コーラスや合いの手は `(oh yeah)` のように括弧に入れ、ハミングも `Na na na` のように書きます。歌わせない番号や絵文字は省きます。

長さを指定しないと、歌詞と構成に合わせて30秒以上の長さが選ばれます。`--duration` を使う場合は歌詞の量も調整します。3分のポップスならヴァース2つ、プレコーラス、サビ2〜3回、ブリッジが目安です。歌詞が多すぎると早口になったり省略されたりし、短いと間奏が長くなります。

## 説明より優先される設定

以下はプランに直接反映されます。ウェブ画面のオプションからも指定できます。詳細は [API](API.md) を参照してください。

| 項目 | コマンドライン | HTTP API |
| --- | --- | --- |
| 長さ | `--duration 180`（最大600秒） | `duration`, `max_duration` |
| テンポ | | `bpm` |
| 調 | | `keyscale`（`B♭ major`、`F# minor` など） |
| 拍子 | | `timesignature`（3、4、6） |
| 楽譜を先に生成 | `--abc` | `abc: true` |
| 楽譜を指定 | `--score song.abc` | `score` |
| シード | `--seed 42` | `seed` |

曲は指定時間より少し早く終わることがあります。生成結果で実際の長さを確認してください。楽譜はABC、MIDI、MusicXMLで保存でき、編集したABCを再利用できます。シードによる再現には同じ重み、バックエンド、精度、同時実行数が必要です。`sampling` はプラン、楽譜、音楽別の設定です。音楽の温度を上げると多様さと誤りが増え、下げると反復が増えます。

## カバーとリテイク

[カバー](COVER.md)（`--cover song.mp3`）は元の曲の旋律、コード、長さを引き継ぎます。歌詞を省略すると元の歌詞を使います。新しいスタイル、歌声、楽器を説明してください。`acemusic retake ID --at 30` では冒頭30秒を残し、続きだけを別のシードで再生成できます。

## 確認事項

ジャンル、声、楽器、雰囲気が矛盾していないか、セクションとサビの繰り返しが書かれているか、文字数と曲の長さが合っているかを確認します。説明を書き直す前に、別のシードも試してみてください。
