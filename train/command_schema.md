# Komut şeması (v1.1)

v1.1 değişiklikleri: am/pm belirsiz saatlerde `"ampm":false` bayrağı; `query`'de baştaki "the" korunur; `set_alarm`'a `in_minutes`; `thermostat`'a `action` ("on"/"off").

Model, kullanıcının İngilizce cümlesini **tek satırlık, boşluksuz (compact) JSON**'a çevirir. Anahtar sırası sabittir: `intent`, `slots`, (varsa) `missing`.

```
{"intent":"<intent>","slots":{...}}
{"intent":"<intent>","slots":{...},"missing":["<slot>",...]}
```

Kurallar:
- Yalnızca kullanıcının söylediği bilgiler slot olur; söylenmeyen isteğe bağlı slot **hiç yazılmaz** (null yazılmaz).
- Zorunlu bir slot eksikse slot yazılmaz, adı `missing` listesine girer (cihaz/sunucu kullanıcıya geri sorar).
- Model saati bilmez: göreli zamanlar (`in 20 minutes`) dönüştürülmez, aşağıdaki göreli alanlarla verilir.
- Saatler 24 saat biçiminde `"HH:MM"`. `7 am` → `"07:00"`, `7 pm` → `"19:00"`. am/pm belirtilmemişse ve bağlamdan da anlaşılmıyorsa (`at 7`, `half past two`) saat duyulduğu gibi 1–12 aralığında yazılır (`"07:00"`, `"02:30"`) ve aynı slot nesnesine `"ampm":false` eklenir; sunucu en yakın gelecek saati (sabah ya da akşam) seçer. Bağlam belirliyse bayrak yok: "wake me up"/"get up" uyanma fiilleri sabah sayılır (`wake me up at 6:30` → `"06:30"`), `tonight at 8` → `"20:00"`, `noon` → `"12:00"`, `midnight` → `"00:00"`, `19:30` → `"19:30"`. `ampm` her zaman `time`'dan hemen sonra gelir.
- Sayılar JSON sayısıdır, string değil.
- Tüm string slot değerleri küçük harftir; `text`/`label` kullanıcının kelimeleriyle, baştaki "to"/"the"/"my" gibi kelimeler atılarak yazılır. **`query` istisnadır**: isimlerin parçası olabileceği için baştaki "the" korunur (`play the beatles` → `"the beatles"`).
- Bu 8 intent dışındaki her şey (sohbet, soru, desteklenmeyen cihaz) → `{"intent":"unknown","slots":{}}`.

| intent | slotlar | zorunlu |
|---|---|---|
| `set_alarm` | `time` ("HH:MM") [+ `ampm`: false] **veya** `in_minutes` (int, göreli: "wake me up in 20 minutes" → 20), `repeat` ("once"\|"daily"\|"weekdays"\|"weekends"), `label` (str) | `time` ya da `in_minutes` (eksikse `missing:["time"]`) |
| `set_timer` | `seconds` (int, toplam süre), `label` (str) | `seconds` |
| `cancel` | `target` ("alarm"\|"timer"\|"reminder"\|"all"), `label` (str) | `target` |
| `light` | `action` ("on"\|"off"\|"dim"\|"brighten"\|"set"), `room` (str, küçük harf), `brightness` (int 0–100, `set` için), `color` (str, küçük harf) | `action` |
| `thermostat` | `action` ("on"\|"off", ısıtmayı/klimayı aç-kapa), `celsius` (sayı, mutlak) **veya** `delta` (sayı, ±, göreli: "a bit warmer" → 1), `room` (str). Slot sırası: action, celsius/delta, room | `action`, `celsius` ya da `delta`'dan en az biri (hiçbiri yoksa `missing:["celsius"]`) |
| `media` | `action` ("play"\|"pause"\|"resume"\|"stop"\|"next"\|"previous"\|"volume_up"\|"volume_down"\|"set_volume"), `query` (str, şarkı/sanatçı/tür), `volume` (int 0–100) | `action` |
| `reminder` | `text` (str), `time` ("HH:MM") [+ `ampm`: false] **veya** `in_minutes` (int), `day` ("today"\|"tomorrow"\|weekday adı küçük harf) | `text` |
| `weather` | `location` (str), `day` ("today"\|"tomorrow"\|weekday adı) | — |
| `unknown` | — | — |

Örnekler:

```
Wake me up at 6:30 every weekday   → {"intent":"set_alarm","slots":{"time":"06:30","repeat":"weekdays"}}
Set an alarm                        → {"intent":"set_alarm","slots":{},"missing":["time"]}
Timer for an hour and a half        → {"intent":"set_timer","slots":{"seconds":5400}}
Pasta timer, 12 minutes             → {"intent":"set_timer","slots":{"seconds":720,"label":"pasta"}}
Turn off the kitchen lights         → {"intent":"light","slots":{"action":"off","room":"kitchen"}}
Bedroom lights to 30 percent        → {"intent":"light","slots":{"action":"set","room":"bedroom","brightness":30}}
Make it a bit warmer                → {"intent":"thermostat","slots":{"delta":1}}
Set the heat to 22                  → {"intent":"thermostat","slots":{"celsius":22}}
Skip this song                      → {"intent":"media","slots":{"action":"next"}}
Remind me to call mom in 20 minutes → {"intent":"reminder","slots":{"text":"call mom","in_minutes":20}}
Remind me at 5                      → {"intent":"reminder","slots":{"time":"05:00","ampm":false},"missing":["text"]}
Wake me up in 20 minutes            → {"intent":"set_alarm","slots":{"in_minutes":20}}
Turn the heating off                → {"intent":"thermostat","slots":{"action":"off"}}
Play the beatles                    → {"intent":"media","slots":{"action":"play","query":"the beatles"}}
Will it rain tomorrow in Izmir?     → {"intent":"weather","slots":{"location":"izmir","day":"tomorrow"}}
Cancel my alarm                     → {"intent":"cancel","slots":{"target":"alarm"}}
Tell me a joke                      → {"intent":"unknown","slots":{}}
```

Sohbet şablonu (SFT ve çıkarımda aynı):

```
<|im_start|>system
Convert the command to JSON.<|im_end|>
<|im_start|>user
{cümle}<|im_end|>
<|im_start|>assistant
{json}<|im_end|>
```
