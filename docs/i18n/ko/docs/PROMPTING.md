# ACE Music V1 Flash 프롬프트 작성법

곡이 어떻게 들릴지 적은 **설명(캡션)**과 구간 태그를 붙인 **가사**를 입력합니다. 가사는 생략할 수 있습니다. `acemusic examples`에서 30개 언어와 연주곡 40곡을 포함한 예시 200개를 볼 수 있습니다. [평가](RESULTS.md)에도 사용한 예시입니다. 원하는 곡과 가까운 예시부터 바꿔 보세요.

## 모델이 읽는 입력

언어 모델은 다음 형식으로 입력을 받습니다. 가사는 각 줄의 앞뒤 공백을 제거합니다.

```text
# Caption
{your description}

# Lyric
{your lyrics, each line stripped of leading and trailing spaces}
```

모델은 먼저 템포, 조성, 박자, 길이, 언어와 설명을 다시 정리한 계획을 작성합니다. 필요하면 ABC 악보를 만든 뒤 계획에 따라 음악을 생성합니다. 생성 중에는 `acemusic run`으로, 완료 후에는 `acemusic show ID --json`으로 계획을 볼 수 있습니다.

설명은 필수이며 가사와 합쳐 최대 4,096자입니다. 가사가 비어 있거나 `[Intro]` 같은 태그만 있으면 노랫말 없는 연주곡이 됩니다.

## 설명

청자가 들을 소리를 문단이나 태그 목록으로 씁니다. 문단으로 쓴 예입니다.

```text
Classic barroom country: bright lead, shuffling drums and upright-style bass walking on the 2 and 4.
Fiddle answers the vocal lines, steel guitar swells in the turnarounds. Male vocals, tight stacked
harmonies on the hook. Energy builds from toe-tap to full line-dance by the final chorus.
```

태그를 나열한 예입니다.

```text
Retrowave, punch drums, crunch guitars, female expressive vocal, background voices,
brass orchestra, saxophone solo, electric guitar solo, staccato strings
```

- **장르와 스타일**은 신스웨이브, 보사노바처럼 구체적으로 적습니다. 서로 다른 스타일을 섞어도 좋습니다.
- **목소리**는 음역과 창법, 화음 등을 적습니다. 연주곡은 설명에 `instrumental`이라고 쓰고 가사를 비워 둡니다.
- **악기**는 곡을 이끄는 소리, **분위기**는 곡이 진행되면서 달라지는 감정과 에너지, **프로덕션**은 음색과 공간감을 설명합니다.
- 설명에 쓴 **템포**는 참고 사항입니다. 정확한 템포가 필요하면 설정에서 지정합니다.

예시 설명은 약 30~600자이며 중앙값은 약 350자입니다. 한두 문장으로 구체적으로 써도 충분합니다. 가수 이름보다 소리의 특징을 설명하고 상충하는 지시는 피합니다. 어떤 언어로든 설명할 수 있지만 예시가 많은 영어로 설명을 쓰고 노래할 언어로 가사를 쓰면 안정적입니다.

## 가사

구간별로 가사를 묶고 각 구간 앞에 대괄호로 태그를 씁니다.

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

### 구간 태그

`[Intro]`, `[Verse 1]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Guitar Solo]`, `[Outro]` 등을 사용합니다. 하이픈 뒤에 짧은 편곡 지시를 넣어 악기나 가수가 등장하는 지점을 정합니다. 가사가 없는 구간은 연주로 진행됩니다. 절에는 번호를 붙이고 후렴이 돌아올 때마다 가사를 다시 적습니다. 연주곡도 태그만으로 구성을 정할 수 있습니다.

```text
[Intro - Talkbox Synth Lead over Filtered Beat]

[Groove A - Driving G-Funk Beat, Rolling Bass]

[Hook - Bright Synth Whistle Lead, Claps]

[Breakdown - Bass and Kick Only]

[Outro - Beat Drops Out, Synth Tail]
```

### 가사 한 줄과 곡 길이

약 30개 언어를 지원하며 언어는 가사에서 감지합니다. 한 줄에 한 프레이즈를 적고 같은 구간에서는 줄 길이를 비슷하게 맞추세요. 코러스와 추임새는 `(oh yeah)`처럼 괄호에 넣고 허밍도 `Na na na`처럼 적습니다. 노래에 들어가지 않을 번호와 이모지는 뺍니다.

길이를 정하지 않으면 가사와 구간 수에 맞춰 30초 이상의 길이를 선택합니다. `--duration`을 지정할 때는 가사 분량도 맞추세요. 3분짜리 팝송에는 보통 두 절과 프리코러스, 두세 번의 후렴, 브리지가 들어갑니다. 가사가 많으면 빨리 부르거나 일부를 생략하고, 적으면 연주 구간이 길어집니다.

## 설명보다 우선하는 설정

다음 값은 계획에 직접 반영됩니다. 웹 화면의 옵션에서도 지정할 수 있습니다. 자세한 내용은 [API](API.md)를 참고하세요.

| 항목 | 명령줄 | HTTP API |
| --- | --- | --- |
| 길이 | `--duration 180` (최대 600초) | `duration`, `max_duration` |
| 템포 | | `bpm` |
| 조성 | | `keyscale` (`B♭ major`, `F# minor` 등) |
| 박자 | | `timesignature` (3, 4, 6) |
| 악보 먼저 생성 | `--abc` | `abc: true` |
| 악보 지정 | `--score song.abc` | `score` |
| 시드 | `--seed 42` | `seed` |

곡이 지정한 시간보다 조금 일찍 끝날 수 있습니다. 결과에서 실제 길이를 확인합니다. 악보는 ABC, MIDI, MusicXML로 저장할 수 있고 편집한 ABC를 다시 쓸 수 있습니다. 시드로 재현하려면 가중치, 백엔드, 정밀도, 동시 실행 수가 같아야 합니다. `sampling`은 계획, 악보, 음악별로 설정합니다. 음악 온도를 높이면 다양성과 오류가 늘고 낮추면 반복이 늘어납니다.

## 커버와 리테이크

[커버](COVER.md)(`--cover song.mp3`)는 원곡의 멜로디, 코드, 길이를 유지하며 별도 가사가 없으면 원래 가사를 사용합니다. 새로운 스타일과 목소리, 악기를 설명하세요. `acemusic retake ID --at 30`은 처음 30초를 유지하고 나머지를 새 시드로 다시 생성합니다.

## 확인 사항

장르, 목소리, 악기, 분위기가 서로 맞는지, 구간과 반복되는 후렴을 모두 썼는지, 글자 수와 곡 길이가 적절한지 확인하세요. 설명을 고치기 전에 다른 시드도 시도해 보세요.
