"""v4 komut verisi üretimi: geniş slot sözlükleri + üslup eksenleri + doğrulayıcı (Ollama qwen3:14b).

Neden: v2 verisi dar (21 oda, 30 şehir, 47 hatırlatma metni, 12 renk; üslup az) -> model eski test setinde
EM 0.92, yeni (dağılım dışı ifadeli) sette çok daha düşük. v4 aynı yöntemi (JSON -> cümle, etiket bizde)
çok daha geniş değer havuzları ve konuşma üsluplarıyla tekrarlar.

Kendi kendine yeterli: yalnızca standart kütüphane + yanındaki schema.py. Colab'da (T4 + Ollama) çalışır,
`finalize` adımı PC'de çalışır (varsa train/convert_v2.clean_v2 ile ek temizlik yapar).

    python gen_data_v4.py selftest                         # sahte LLM ile birim testleri (model çağrısı yok)
    python gen_data_v4.py show --k 6                       # örnek üretim/doğrulama promptu
    python gen_data_v4.py promptstats --n 3000             # prompt boyutları (karakter)
    python gen_data_v4.py gen --n 50 --out_dir out         # deneme
    python gen_data_v4.py gen --n 14000 --out_dir out      # tam üretim; kesilirse AYNI komut kaldığı yerden sürer
    python gen_data_v4.py finalize --raw out/raw_v4.jsonl  # (PC) filtre + sızıntı + gürültü artırımı + v4 train/val

Akış (sunum için):
  1. build_specs: her spec_id için kendi RNG'si (seed, id) -> hedef JSON + "anlam" notları + cümlede BİREBİR
     geçmesi gereken ifadeler (must: slot değerleri, saat/süre söyleyişi) + üslup ekseni. Saat ve süre
     ifadelerini program seçer ("half seven", "oh six hundred", "1h 30m", "three quarters of an hour"), etiket
     o ifadeden kurala göre hesaplanır -> etiket doğruluğu LLM'e bağlı değildir.
  2. gen: LLM her hedef için bir kullanıcı cümlesi yazar (temperature 0.9), ikinci çağrı (temperature 0)
     cümle-JSON çiftini evet/hayır doğrular. Ham çıktı append-only raw_v4.jsonl (spec_id anahtarlı).
  3. finalize: şema + kural filtreleri (must ifadeleri, slot değerleri cümlede, am/pm bağlamı, gün kuralları,
     üslup sızıntısı), hakem, tekrar, test sızıntısı (yalnızca sayı basar), etiket koruyan gürültü artırımı
     (küçük harf/noktalamasız, dolgu kelimesi, değer olmayan kelimelerde yazım hatası), v2 ile birleştirme.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from schema import SLOT_ORDER, dumps, validate  # noqa: E402

STR_SLOTS = ("label", "room", "text", "query", "location", "color")
DAYS = ["today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WEEKDAYS = DAYS[2:]


def L(s):
    return list(dict.fromkeys(x.strip() for x in s.split(",") if x.strip()))


# ============================================================================
# Değer havuzları (hepsi küçük harf; room/color/location "the"/"to" ile, text/label "the"/"to"/"my" ile başlamaz)
# ============================================================================
ROOMS = L("""kitchen, bedroom, living room, bathroom, office, hallway, garage, dining room, basement, kids room,
guest room, porch, balcony, attic, nursery, study, master bedroom, laundry room, garden, upstairs, downstairs,
lounge, den, family room, playroom, pantry, closet, walk-in closet, mudroom, foyer, entryway, front hall, landing,
stairs, staircase, sunroom, conservatory, library, gym, home gym, workshop, shed, greenhouse, patio, deck, terrace,
backyard, front yard, driveway, loft, studio, music room, game room, media room, cinema room, home theater,
man cave, craft room, sewing room, wine cellar, cellar, utility room, boiler room, storage room, spare room,
spare bedroom, second bedroom, main bedroom, emma's room, leo's room, baby's room, toddler room, ensuite,
powder room, half bath, guest bathroom, upstairs bathroom, downstairs toilet, toilet, shower room, washroom,
back porch, front porch, breakfast nook, kitchenette, reading nook, hobby room, prayer room, meditation room,
yoga room, dressing room, cloakroom, granny flat, guest house, pool house, poolside, garden shed, carport, veranda,
gazebo, courtyard, rooftop, roof terrace, bar area, dining area, living area, corridor, upstairs hallway,
downstairs hallway, lobby, kids bathroom, kids bedroom, twins room, dad's office, mum's room, attic bedroom,
basement bedroom, ground floor, first floor, second floor, top floor, back room, front room, sitting room,
drawing room, parlor, snug, boot room, larder, sauna, games room, tv room, computer room, server room,
back garden, front garden, side yard, entrance, stairwell, boys room, girls room, office upstairs, attic office,
garden office, laundry, scullery, play area, study nook, guest suite, primary bedroom, ali's room, zeynep's room""")
COLORS = L("""red, blue, green, yellow, purple, orange, pink, white, warm white, cool white, soft white, daylight,
teal, turquoise, cyan, magenta, lavender, lilac, violet, indigo, navy blue, sky blue, baby blue, royal blue,
light blue, dark blue, mint green, lime green, forest green, emerald, sea green, olive, gold, golden, amber, peach,
coral, salmon, crimson, scarlet, maroon, burgundy, rose, hot pink, fuchsia, beige, cream, ivory, candlelight,
sunset orange, tangerine, aqua, mauve, plum, rust, copper, bright white, natural white, ice blue, neon green,
lemon yellow, warm yellow, deep red, pale pink, cherry red, ocean blue, cornflower blue, jade, honey""")
CITIES_TR = L("""istanbul, ankara, izmir, antalya, bursa, adana, konya, gaziantep, mersin, kayseri, eskisehir,
diyarbakir, samsun, denizli, sanliurfa, malatya, trabzon, erzurum, elazig, sivas, manisa, balikesir,
kahramanmaras, aydin, tekirdag, sakarya, kocaeli, izmit, mugla, bodrum, fethiye, marmaris, kusadasi, alanya,
cesme, canakkale, edirne, afyon, afyonkarahisar, usak, kutahya, isparta, burdur, rize, ordu, giresun, artvin,
kars, mardin, hatay, antakya, iskenderun, nevsehir, cappadocia, aksaray, nigde, zonguldak, bolu, duzce, yalova,
bilecik, tokat, amasya, corum, sinop, kastamonu, karabuk, bartin, yozgat, erzincan, bitlis, adiyaman, osmaniye,
igdir, ardahan, bayburt, kas, kalkan, datca, ayvalik, safranbolu, uludag, pamukkale, kadikoy, besiktas, uskudar""")
CITIES_WORLD = L("""london, paris, new york, berlin, tokyo, madrid, rome, chicago, amsterdam, seoul, cairo, dubai,
sydney, toronto, boston, barcelona, los angeles, vienna, oslo, san francisco, athens, moscow, lisbon, porto,
dublin, edinburgh, glasgow, manchester, liverpool, birmingham, leeds, bristol, cardiff, belfast, brussels,
antwerp, rotterdam, copenhagen, stockholm, helsinki, reykjavik, warsaw, krakow, prague, budapest,
bucharest, sofia, belgrade, zagreb, ljubljana, sarajevo, skopje, tirana, thessaloniki, nicosia, tbilisi, baku,
yerevan, kyiv, odesa, minsk, riga, tallinn, vilnius, munich, hamburg, frankfurt, cologne, stuttgart, zurich,
geneva, bern, milan, naples, venice, florence, turin, seville, valencia, malaga, bilbao, marseille, lyon, nice,
bordeaux, toulouse, tehran, baghdad, beirut, amman, riyadh, jeddah, doha, abu dhabi, muscat, kuwait city,
tel aviv, jerusalem, karachi, lahore, islamabad, delhi, new delhi, mumbai, bangalore, chennai, kolkata,
hyderabad, dhaka, kathmandu, colombo, bangkok, hanoi, ho chi minh city, singapore, kuala lumpur, jakarta, bali,
manila, hong kong, taipei, shanghai, beijing, shenzhen, osaka, kyoto, busan, melbourne, brisbane, perth,
auckland, wellington, vancouver, montreal, calgary, ottawa, seattle, portland, denver, austin, dallas, houston,
miami, atlanta, phoenix, las vegas, san diego, new orleans, nashville, detroit, philadelphia, washington,
baltimore, pittsburgh, minneapolis, honolulu, anchorage, mexico city, guadalajara, cancun, havana, bogota,
lima, quito, santiago, buenos aires, montevideo, sao paulo, rio de janeiro, brasilia, caracas, lagos, accra,
nairobi, addis ababa, kampala, dar es salaam, johannesburg, cape town, durban, casablanca, marrakech, tunis,
algiers, dakar, almaty, tashkent, bishkek, ulaanbaatar, novosibirsk, saint petersburg, kazan, sochi, split,
dubrovnik, salzburg, innsbruck, bruges, luxembourg, monaco, valletta, palermo, ibiza, mallorca, tenerife""")
CITIES = CITIES_TR + CITIES_WORLD
ARTISTS = L("""taylor swift, coldplay, adele, miles davis, daft punk, bob marley, eminem, bts, metallica,
ed sheeran, billie eilish, drake, beethoven, mozart, bach, chopin, vivaldi, sezen aksu, tarkan, frank sinatra,
nirvana, pink floyd, arctic monkeys, dua lipa, lana del rey, kendrick lamar, fleetwood mac, radiohead, oasis,
beyonce, rihanna, bruno mars, lady gaga, kanye west, travis scott, sza, olivia rodrigo, harry styles,
ariana grande, post malone, bad bunny, shakira, karol g, rosalia, stromae, aya nakamura, rammstein, abba,
queen, u2, muse, blur, gorillaz, depeche mode, kraftwerk, bjork, sigur ros, norah jones, ella fitzgerald,
louis armstrong, nina simone, john coltrane, herbie hancock, chet baker, bill evans, ludovico einaudi,
hans zimmer, john williams, yiruma, max richter, aphex twin, deadmau5, avicii, calvin harris, david guetta,
tiesto, skrillex, fred again, peggy gou, barry manilow, elvis presley, johnny cash, dolly parton, willie nelson,
luke combs, morgan wallen, kacey musgraves, chris stapleton, bob dylan, neil young, joni mitchell,
leonard cohen, david bowie, prince, michael jackson, whitney houston, stevie wonder, marvin gaye,
aretha franklin, james brown, tina turner, amy winehouse, sade, lauryn hill, erykah badu, frank ocean,
tyler the creator, childish gambino, j cole, nas, jay z, tupac, notorious big, snoop dogg, dr dre, ice cube,
50 cent, nicki minaj, cardi b, megan thee stallion, doja cat, lizzo, sia, lorde, florence and the machine,
hozier, mumford and sons, of monsters and men, imagine dragons, linkin park, green day, foo fighters,
red hot chili peppers, pearl jam, soundgarden, alice in chains, ac dc, led zeppelin, black sabbath,
iron maiden, slipknot, system of a down, tool, muse, ezhel, mabel matiz, manga, baris manco, cem karaca,
zeki muren, ajda pekkan, muslum gurses, duman, mor ve otesi, athena, sertab erener, kenan dogulu, hadise,
gaye su akyol, altin gun, ibrahim tatlises, orhan gencebay, fazil say, idil biret, buika, cesaria evora,
fela kuti, burna boy, wizkid, tems, youssou ndour, ali farka toure, ravi shankar, ar rahman, nusrat fateh ali khan,
fairuz, umm kulthum, amr diab, nancy ajram, enya, clannad, yanni, kenny g, andrea bocelli, luciano pavarotti,
maria callas, celine dion, mariah carey, shania twain, alanis morissette, avril lavigne, pink, kelly clarkson,
justin bieber, the kid laroi, sabrina carpenter, chappell roan, phoebe bridgers, mitski, clairo, beabadoobee,
boygenius, bon iver, sufjan stevens, fleet foxes, vampire weekend, tame impala, mgmt, glass animals, khruangbin""")
THE_BANDS = L("""the beatles, the weeknd, the rolling stones, the killers, the cure, the doors, the eagles,
the white stripes, the police, the cranberries, the strokes, the smiths, the clash, the who, the kinks,
the beach boys, the ramones, the pixies, the national, the xx, the 1975, the black keys, the lumineers,
the chainsmokers, the fugees, the supremes, the temptations, the jackson 5, the bee gees, the carpenters,
the velvet underground, the stone roses, the verve, the libertines, the arctic sound, the pogues,
the dubliners, the prodigy, the chemical brothers, the offspring, the script, the vamps, the neighbourhood,
the band camino, the war on drugs, the shins, the decemberists, the head and the heart, the marias,
the beatles anthology, the greatest showman soundtrack, the lion king soundtrack""")
SONGS_BY = L("""yesterday by the beatles, thriller by michael jackson, hello by adele, yellow by coldplay,
wonderwall by oasis, halo by beyonce, roar by katy perry, creep by radiohead, zombie by the cranberries,
believer by imagine dragons, levitating by dua lipa, smells like teen spirit by nirvana, hey jude by the beatles,
lose yourself by eminem, bohemian rhapsody by queen, hotel california by the eagles, imagine by john lennon,
blinding lights by the weeknd, shape of you by ed sheeran, bad guy by billie eilish, rolling in the deep by adele,
dancing queen by abba, take on me by aha, africa by toto, africa by weezer, stairway to heaven by led zeppelin,
purple rain by prince, superstition by stevie wonder, respect by aretha franklin, valerie by amy winehouse,
heroes by david bowie, hallelujah by leonard cohen, jolene by dolly parton, ring of fire by johnny cash,
simge by tarkan, kuzu kuzu by tarkan, sen aglama by tarkan, gidiyorum by sezen aksu, cambaz by mor ve otesi,
seni kendime sakladim by duman, as it was by harry styles, flowers by miley cyrus, anti-hero by taylor swift,
cruel summer by taylor swift, espresso by sabrina carpenter, good 4 u by olivia rodrigo, drivers license by olivia rodrigo,
heat waves by glass animals, the less i know the better by tame impala, mr brightside by the killers,
seven nation army by the white stripes, sweet child o mine by guns n roses, back in black by ac dc,
enter sandman by metallica, numb by linkin park, in the end by linkin park, viva la vida by coldplay,
fix you by coldplay, someone like you by adele, despacito by luis fonsi, waka waka by shakira""")
SONGS = L("""bohemian rhapsody, hotel california, imagine, shape of you, blinding lights, yesterday, let it be,
hey jude, thriller, billie jean, wonderwall, creep, yellow, clocks, viva la vida, fix you, halo, single ladies,
toxic, umbrella, rehab, valerie, hallelujah, heroes, space oddity, purple rain, africa, take on me,
sweet caroline, dancing queen, mamma mia, september, superstition, respect, jolene, ring of fire, wagon wheel,
riptide, budapest, perfect, photograph, thinking out loud, someone you loved, as it was, watermelon sugar,
levitating, flowers, espresso, anti-hero, shake it off, love story, bad guy, ocean eyes, happier than ever,
heat waves, mr brightside, seven nation army, smells like teen spirit, come as you are, enter sandman,
nothing else matters, numb, in the end, stairway to heaven, back in black, highway to hell, sweet child o mine,
november rain, simge, kuzu kuzu, sen aglama, gidiyorum, despacito, waka waka, gangnam style, dynamite,
butter, golden hour, moonlight sonata, fur elise, clair de lune, the four seasons, canon in d, air on the g string,
for the first time in forever, let it go, under the sea, a whole new world, happy birthday""")
GENRES = L("""jazz, rock, pop, classical music, lo-fi, lofi beats, hip hop, rap, country music, metal, heavy metal,
punk, indie, indie rock, folk, blues, soul, funk, disco, house, techno, trance, drum and bass, dubstep, edm,
reggae, reggaeton, salsa, bachata, tango, flamenco, k-pop, j-pop, afrobeats, bossa nova, gospel, opera,
ambient music, chillout, chill hop, synthwave, 80s hits, 90s hits, 70s rock, 60s oldies, top 40, turkish pop,
turkish folk music, arabesk, sufi music, film scores, video game music, piano music, guitar music, acoustic covers,
smooth jazz, cool jazz, bebop, grunge, emo, shoegaze, new wave, motown, r&b, trap, drill, grime, garage music,
rock music, pop music, jazz music, reggae music, dance music, workout music, study music, sleep music,
relaxing music, meditation music, yoga music, spa music, christmas music, christmas songs, halloween music,
kids songs, nursery rhymes, lullabies, sea shanties, irish folk, celtic music, bluegrass, latin music""")
MEDIA_MISC = L("""rain sounds, white noise, brown noise, pink noise, ocean waves, thunderstorm sounds, forest sounds,
fireplace sounds, birdsong, whale sounds, my workout playlist, my running playlist, my chill playlist,
my favorites, my liked songs, my road trip playlist, discover weekly, release radar, daily mix 1,
news podcast, the daily, true crime podcast, history podcast, a podcast about space, an audiobook,
bbc radio 4, npr news, jazz radio, the breakfast show""")
QUERY_ADJ = L("relaxing, upbeat, chill, sad, happy, romantic, energetic, calm, mellow, cheerful, groovy, dreamy, spooky, festive")
REMINDER_TEXTS = L("""call mom, call dad, call grandma, call grandpa, call aunt fatma, call uncle mehmet, call the plumber,
call the electrician, call the bank, call the insurance company, call the landlord, call the school, call the vet,
call the dentist, call back the doctor's office, text emre, text alex, text my sister, text sarah back,
email the landlord, email john, email the professor, email the invoice to mark, reply to ayse's email,
send the report, send the contract, send the slides to the team, send flowers to anna, send a birthday card to grandma,
pay rent, pay the electricity bill, pay the gas bill, pay the water bill, pay the phone bill, pay the credit card,
pay the parking ticket, transfer money to mom, renew my passport, renew the car insurance, renew the library card,
renew my gym membership, cancel the gym membership, cancel the free trial, book a vet appointment for luna,
book a dentist appointment, book a haircut, book a table for dinner, book the train tickets, book a doctor's appointment,
take the chicken out of the freezer, defrost the meat, marinate the lamb, put the dough in the fridge,
take the bread out, check the oven, turn off the oven, turn off the stove, turn off the iron, turn off the lights in the garage,
turn the heating down before bed, unplug the heater, close the windows, lock the back door, water the tomatoes,
water the plants, water the garden, feed the fish, feed the cat, feed the dog, walk the dog, give the dog his pills,
give the cat her medicine, clean the litter box, change the bedsheets, change the water filter,
replace the smoke alarm battery, take out the trash, take out the recycling, put the bins out, bring the bins in,
empty the dishwasher, start the washing machine, hang the laundry, fold the laundry, iron my shirt,
pick up the kids, pick up the dry cleaning, pick up the prescription, pick up the package, pick up mom from the airport,
drop off the parcel, drop the car at the garage, return the rental car, return the library books, return the jacket,
buy milk, buy oat milk, buy bread and eggs, buy cat litter, buy batteries, buy a birthday gift for sarah, buy dog food,
buy diapers, buy coffee beans, buy toothpaste, buy lightbulbs, buy a new charger, get gas, get cash, get groceries,
order more coffee, order printer ink, order the cake, take my medicine, take my vitamins, take my pills,
take my blood pressure, use my inhaler, drink water, stretch, stand up and walk, do my physio exercises,
meditate, go for a run, go to the gym, do yoga, study for the exam, finish the slides, finish my essay,
submit my homework, submit the timesheet, submit the expense report, prepare the presentation, practice my speech,
review the pull request, update the budget spreadsheet, back up my laptop, charge my phone, charge the car,
check my email, check the mail, check on grandma, check the tire pressure, check the stock prices,
join the zoom call, join the team meeting, log in to the webinar, register for the course, sign the permission slip,
fill in the tax form, file my taxes, read chapter five, practice guitar, practice piano, learn some spanish words,
start the dishwasher, run the robot vacuum, clean the fridge, clean the bathroom, vacuum the car, wash the car,
mow the lawn, rake the leaves, bring the umbrella, bring the laptop charger, bring the passports, pack my gym bag,
pack lunch for the kids, make a packed lunch, prepare dinner, start cooking dinner, put the roast in, set the table,
set an alarm for the flight, meet ayse at the cafe, visit grandma, wish dad a happy birthday,
congratulate selin, thank the neighbors, ask the boss about the raise, buy tickets for the concert,
book tickets for the match, watch the match, record the show, move the car, move the laundry to the dryer,
put the clothes in the dryer, take the cake out, flip the steak, check the turkey, baste the turkey,
switch the laundry, open the windows, air out the bedroom, close the garage door, lock up the shed,
renew the domain, pay the nanny, tip the cleaner, cancel the newspaper, ring the vet, ring the garage,
post the letter, go to the post office, go to the pharmacy, go to the bank, get a flu shot, schedule a blood test""")
ALARM_LABELS = L("""work, gym, school, medicine, meeting, flight, yoga, running, nap, class, dentist, bus, interview,
exam, church, swimming, breakfast, standup, long run, team meeting, take medicine, pick up kids, catch the train,
feed the dog, water plants, school run, prayer, mosque, shift, late shift, early shift, physio, therapy, pilates,
spin class, football practice, piano lesson, daycare, carpool, ferry, tram, train, airport, checkout, bake sale,
vitamins, insulin, inhaler, baby feeding, bottle, dog walk, jog, cycling, boxing, climbing, swim practice,
rehearsal, lecture, seminar, lab, study session, revision, deadline, client call, zoom, coffee, pickup,
groceries, farmers market, bin day, recycling, stretch, meditation, sunrise, fishing, hike, ski lesson, sahur,
iftar, quran class, driving lesson, court, doctor, vet, hairdresser, laundry, shuttle, metro, uni, office""")
TIMER_LABELS = L("""pasta, eggs, boiled eggs, soft boiled eggs, rice, tea, green tea, pizza, frozen pizza, laundry, cookies,
workout, plank, meditation, homework, bread, sourdough, oven, steak, study, break, coffee, french press, potatoes,
baked potatoes, soup, cake, chicken, roast chicken, noodles, ramen, pomodoro, reading, nap, power nap, face mask,
hair dye, hair mask, popcorn, brownies, muffins, banana bread, lasagna, salmon, fish, burgers, sausages, ribs,
turkey, roast, brisket, veggies, broccoli, carrots, quinoa, oatmeal, porridge, pancakes, waffles, toast, bagels,
dumplings, dough, pizza dough, marinade, sauce, caramel, jam, fudge, cheesecake, apple pie, risotto, curry,
chili, stew, lentils, chickpeas, corn, mussels, shrimp, menemen, borek, simit, baklava, kofte, pilaf, bulgur,
turkish coffee, manti, sauna, bath, sunbathing, screen time, video games, piano practice, guitar practice,
violin practice, push ups, squats, burpees, stretching, yoga, run, rest, cooldown, warmup, hiit, sprint,
parking, parking meter, dryer, washer, slow cooker, grill, bbq, candle, glue, paint, nail polish, teeth whitening,
timeout, quiet time, story time, bedtime, study block, focus, deep work, presentation, speech, chess, quiz,
tea bag, lamb, kebab, gozleme, lahmacun, flatbread, tortillas, bao, beans, hummus, granola, scones, crumble""")
CANCEL_LABELS = ALARM_LABELS[:60] + TIMER_LABELS[:60] + L("""call mom, dentist, pay rent, medicine, trash, buy milk,
vet, rent, gas bill, passport, laundry, plants, pills, meeting, flight, the kids, emre, report""")
CANCEL_LABELS = list(dict.fromkeys(x for x in CANCEL_LABELS if not x.startswith(("the ", "to ", "my "))))

DEVICES_UNSUPPORTED = L("""tv, television, telly, fan, ceiling fan, blinds, curtains, shades, robot vacuum, vacuum cleaner,
roomba, door lock, front door, back door, garage door, gate, dishwasher, washing machine, dryer, oven, stove,
microwave, kettle, coffee machine, espresso machine, toaster, sprinkler, sprinklers, pool pump, air purifier,
humidifier, dehumidifier, security camera, doorbell, alarm system, projector, printer, computer, wifi router,
fridge, freezer, hot tub, lawn mower, car, ev charger, garage heater, smart plug, extractor fan, hood fan,
water fountain, baby monitor, xbox, playstation, game console, sound bar, radio, tablet, laptop, phone""")
LIGHT_WORDS = L("""lights, light, lamp, lamps, bulbs, ceiling light, overhead lights, leds, fairy lights, light strip,
strip lights, spotlights, chandelier, reading lamp, floor lamp, bedside lamp, night light, downlights, pendant lights""")
THERMO_WORDS = L("""heating, heat, heater, thermostat, ac, air con, aircon, air conditioning, air conditioner, radiators,
central heating, climate control, temperature, temp, underfloor heating, cooling""")
SEED_WORDS = L("""ocean, football, grandma, pizza, mars, piano, taxes, volcano, birthday, dinosaur, coffee, exam, car,
cat, bank, museum, train, summer, chess, garden, moon, phone, doctor, movie, turkey, egypt, computer, money, wedding,
snow, book, shoes, dog, rice, bridge, olympics, guitar, airport, neighbor, spider, penguin, bitcoin, recipe, history,
basketball, netflix, homework, sushi, ramadan, bayram, cappadocia, istanbul traffic, rome, astronaut, robot, physics,
yoga, marathon, vacation, hotel, laptop, printer, wifi, haircut, perfume, tea, baklava, kebab, simit, ferry, bosphorus,
taylor swift, the beatles, alarm clocks, light bulbs, thermostats, timers, speakers, headphones, playlists""")

# ============================================================================
# Sayı / saat / süre ifadeleri (etiket ifadeden kurala göre hesaplanır)
# ============================================================================
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def nw(n, rng=None):
    """0..199 -> İngilizce sayı kelimesi ('twenty-five' / 'twenty five', 'a hundred and twenty')."""
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        if not o:
            return TENS[t]
        sep = "-" if rng is None or rng.random() < 0.6 else " "
        return TENS[t] + sep + ONES[o]
    head = "a hundred" if rng is None or rng.random() < 0.5 else "one hundred"
    return head if n == 100 else f"{head} and {nw(n - 100, rng)}"


HOURW = {h: ONES[h] for h in range(1, 13)}
PAST = {5: "five past", 10: "ten past", 15: "quarter past", 20: "twenty past", 25: "twenty-five past", 30: "half past"}
TO = {35: "twenty-five to", 40: "twenty to", 45: "quarter to", 50: "ten to", 55: "five to"}


def fmt_time(h, m):
    return f"{h:02d}:{m:02d}"


def minute_words(m, rng):
    return ("oh " + ONES[m]) if m < 10 else nw(m, rng)


def base12(rng, h12, m, form):
    """12 saatlik söyleyiş (am/pm bağlamı yok). form: digits|words|pastto."""
    if form == "pastto" and (m in PAST or (m in TO and h12 != 12)):   # "quarter to one" = 12:45 -> rakamla yaz
        if m in PAST:
            p = PAST[m]
            if m == 15 and rng.random() < 0.3:
                p = "a quarter past"
            return f"{p} {HOURW[h12] if rng.random() < 0.8 else h12}"
        nxt = h12 % 12 + 1
        p = TO[m]
        if m == 45 and rng.random() < 0.3:
            p = "a quarter to"
        return f"{p} {HOURW[nxt] if rng.random() < 0.8 else nxt}"
    if form == "words":
        if m == 0:
            return HOURW[h12] + (" o'clock" if rng.random() < 0.4 else "")
        return f"{HOURW[h12]} {minute_words(m, rng)}"
    if m == 0:
        return rng.choice([f"{h12}", f"{h12}", f"{h12}:00", f"{h12} o'clock"])
    return f"{h12}:{m:02d}"


def sample_minute(rng, form):
    if form == "pastto":
        return rng.choice(list(PAST) + list(TO))
    return rng.choices([0, 30, 15, 45, 5, 10, 20, 25, 35, 40, 50, 55, 12, 48, 7],
                       [30, 15, 8, 8, 3, 4, 4, 2, 2, 3, 3, 2, 1, 1, 1])[0]


NW24 = {13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
        19: "nineteen", 20: "twenty", 21: "twenty-one", 22: "twenty-two", 23: "twenty-three"}

TIME_KINDS = {"ampm": 20, "ctx": 22, "bare": 17, "wake": 10, "british": 8, "military": 7, "h24": 8, "noonmid": 4,
              "tomorrow_morning": 4}


PERIODS = {"am": (5, 11), "afternoon": (12, 17), "evening": (18, 21), "night": (21, 23)}


def _with_context(rng, intent, h, m, p, suffix_style):
    """Bağlamlı saat: am/pm eki (suffix_style) ya da morning/evening/tonight ipucu."""
    t = fmt_time(h, m)
    if suffix_style:
        suf = "am" if h < 12 else "pm"
        suf = rng.choice([suf, suf, suf[0] + "." + suf[1] + ".", suf.upper()])
        p = p.replace(" o'clock", "")
        p_full = f"{p} {suf}" if (" " in p or rng.random() > 0.35) else f"{p}{suf}"
        return dict(slots={"time": t}, must=[p_full], note=f"time {t}: say exactly '{p_full}'", day=None)
    period = next(k for k, (lo, hi) in PERIODS.items() if lo <= h <= hi)
    cues = {"am": ["in the morning", "this morning"], "afternoon": ["in the afternoon", "this afternoon"],
            "evening": ["in the evening", "this evening", "tonight", "tonight"], "night": ["at night", "tonight"]}[period]
    cue = rng.choice(cues)
    day = "today" if (cue == "tonight" and intent == "reminder") else None
    note = f"time {t}: say the time as '{p}' together with the context '{cue}' (this makes it {t})"
    if day:
        note += "; in a reminder 'tonight' also means day today (write no other day word)"
    return dict(slots={"time": t}, must=[p, cue], note=note, day=day)


def time_expr(rng, intent, kinds=None):
    """Bir saat ifadesi seç. -> {"slots", "must", "note", "day"}; day yalnızca reminder için
    (tonight -> today, tomorrow morning -> tomorrow). Etiket, seçilen ifadeden kurala göre hesaplanır."""
    kinds = dict(kinds or TIME_KINDS)
    if intent != "set_alarm":
        kinds.pop("wake", None)
    if intent != "reminder":
        kinds.pop("tomorrow_morning", None)
    kind = rng.choices(list(kinds), list(kinds.values()))[0]
    if kind == "noonmid":
        if rng.random() < 0.5:
            w = rng.choice(["noon", "midday", "12 noon"])
            return dict(slots={"time": "12:00"}, must=[w], note=f"time 12:00: say '{w}'", day=None)
        w = rng.choice(["midnight", "12 midnight"])
        return dict(slots={"time": "00:00"}, must=[w], note=f"time 00:00: say '{w}'", day=None)
    if kind == "h24":
        h = rng.choice(list(range(13, 24)) + [0])
        m = sample_minute(rng, "digits")
        p = f"{h}:{m:02d}" if h else f"00:{m:02d}"
        return dict(slots={"time": fmt_time(h, m)}, must=[p],
                    note=f"time {fmt_time(h, m)}: write the 24-hour time '{p}' (no am/pm)", day=None)
    if kind == "military":
        h = rng.randint(4, 23)
        m = rng.choice([0, 0, 0, 15, 30, 45])
        hw = NW24.get(h) or ONES[h]
        if m == 0:
            if h < 10:
                p = rng.choice([f"oh {ONES[h]} hundred", f"zero {ONES[h]} hundred", f"oh {ONES[h]} hundred hours",
                                f"0{h}00", f"0{h}00 hours"])
            elif h <= 12:
                p = rng.choice([f"{hw} hundred hours", f"{h}00 hours"])
            else:
                p = rng.choice([f"{hw} hundred", f"{hw} hundred hours", f"{h}00 hours"])
        elif h < 10:
            p = rng.choice([f"oh {ONES[h]} {nw(m)}", f"0{h}{m:02d}", f"0{h}{m:02d} hours"])
        elif h <= 12:
            p = f"{h}{m:02d} hours"
        else:
            p = rng.choice([f"{hw} {nw(m)}", f"{h}{m:02d} hours", f"{hw} {nw(m)} hours"])
        return dict(slots={"time": fmt_time(h, m)}, must=[p],
                    note=f"time {fmt_time(h, m)}: military/24-hour style, say exactly '{p}' (no am/pm)", day=None)
    form = rng.choices(["digits", "words", "pastto"], [45, 30, 25])[0]
    if kind == "british":
        h12 = rng.randint(1, 12)
        if rng.random() < 0.7:
            m = 30
            p = f"half {HOURW[h12] if rng.random() < 0.75 else h12}"
        else:
            m = rng.choice([15, 45, 50, 40, 10, 20])
            p = base12(rng, h12, m, "pastto")
        if rng.random() < 0.5:
            return dict(slots={"time": fmt_time(h12, m), "ampm": False}, must=[p],
                        note=(f"time {fmt_time(h12, m)} + ampm false: British '{p}' means {h12}:{m:02d}; say it WITHOUT "
                              "am/pm and WITHOUT any morning/evening/tonight word"
                              + (" and WITHOUT wake-up verbs (use 'alarm for', 'set an alarm')"
                                 if intent == "set_alarm" else "")), day=None)
        hs = [h for lo, hi in PERIODS.values() for h in range(lo, hi + 1) if (h % 12 or 12) == h12]
        return _with_context(rng, intent, rng.choice(hs), m, p, suffix_style=False)
    if kind == "bare":
        h12 = rng.randint(1, 12)
        m = sample_minute(rng, form)
        p = base12(rng, h12, m, form)
        return dict(slots={"time": fmt_time(h12, m), "ampm": False}, must=[p],
                    note=(f"time {fmt_time(h12, m)} + ampm false: say the time as '{p}' WITHOUT am/pm, WITHOUT any "
                          "morning/afternoon/evening/tonight/night word and WITHOUT 24-hour time"
                          + ("; NO wake-up verbs (say 'set an alarm for', 'alarm at')" if intent == "set_alarm" else "")),
                    day=None)
    if kind == "wake":
        h12 = rng.randint(4, 10)
        m = sample_minute(rng, form)
        p = base12(rng, h12, m, form)
        return dict(slots={"time": fmt_time(h12, m)}, must=[p],
                    note=(f"time {fmt_time(h12, m)}: use a wake-up verb ('wake me up at', 'get me up at', 'I need to "
                          f"get up at') with the time '{p}', no am/pm (wake-up verbs mean morning)"), day=None)
    if kind == "tomorrow_morning":
        h12 = rng.randint(5, 11)
        m = sample_minute(rng, form)
        if form == "pastto" and m in TO and h12 == 11:
            m = 30
        p = base12(rng, h12, m, form)
        return dict(slots={"time": fmt_time(h12, m)}, must=[p, "tomorrow morning"],
                    note=f"time {fmt_time(h12, m)}: say '{p}' together with 'tomorrow morning' (so day is tomorrow)",
                    day="tomorrow")
    # ampm (am/pm eki) ya da ctx (morning/afternoon/evening/tonight ipucu)
    period = rng.choices(list(PERIODS), [40, 22, 28, 10])[0]
    lo, hi = PERIODS[period]
    h = rng.randint(lo, hi)
    m = sample_minute(rng, form)
    if m in TO and h % 12 == 11:      # "quarter to twelve pm" belirsiz -> kullanma
        m = rng.choice(list(PAST))
    p = base12(rng, h % 12 or 12, m, form)
    return _with_context(rng, intent, h, m, p, suffix_style=(kind == "ampm"))


# ---------------------------------------------------------------- süreler
FRACTIONS = [  # (ifade, bileşenler, göreli (in_*) için uygun mu)
    ("half an hour", {"minutes": 30}, True), ("a half hour", {"minutes": 30}, True),
    ("half hour", {"minutes": 30}, True),
    ("a quarter of an hour", {"minutes": 15}, True), ("quarter of an hour", {"minutes": 15}, True),
    ("three quarters of an hour", {"minutes": 45}, True),
    ("an hour and a half", {"hours": 1, "minutes": 30}, True),
    ("one and a half hours", {"hours": 1, "minutes": 30}, True), ("1.5 hours", {"hours": 1, "minutes": 30}, True),
    ("1.5 hrs", {"hours": 1, "minutes": 30}, True),
    ("two and a half hours", {"hours": 2, "minutes": 30}, True), ("2.5 hours", {"hours": 2, "minutes": 30}, True),
    ("three and a half hours", {"hours": 3, "minutes": 30}, True),
    ("two hours and a half", {"hours": 2, "minutes": 30}, True),
    ("an hour and a quarter", {"hours": 1, "minutes": 15}, True),
    ("a minute and a half", {"minutes": 1, "seconds": 30}, False),
    ("one and a half minutes", {"minutes": 1, "seconds": 30}, False),
    ("two and a half minutes", {"minutes": 2, "seconds": 30}, False),
    ("three and a half minutes", {"minutes": 3, "seconds": 30}, False),
    ("four and a half minutes", {"minutes": 4, "seconds": 30}, False),
    ("five and a half minutes", {"minutes": 5, "seconds": 30}, False),
    ("seven and a half minutes", {"minutes": 7, "seconds": 30}, False),
    ("ten and a half minutes", {"minutes": 10, "seconds": 30}, False),
    ("half a minute", {"seconds": 30}, False),
]
ABBR = {"hours": ["h", "hr", "hrs", "hour"], "minutes": ["m", "min", "mins", "min"], "seconds": ["s", "sec", "secs", "sec"]}
DUR_FORMS = {"digits": 32, "abbrev": 25, "words": 23, "fraction": 20}


def sample_comp(rng, rel=False):
    if rel:
        kind = rng.choices(["min", "hour", "hm", "bigmin"], [55, 25, 12, 8])[0]
    else:
        kind = rng.choices(["min", "hour", "sec", "hm", "ms", "bigmin", "bigsec", "hms"], [44, 12, 11, 9, 11, 5, 5, 3])[0]
    if kind == "min":
        return {"minutes": rng.choice(list(range(1, 60)) + [5, 10, 15, 20, 25, 30, 30, 40, 45, 45, 50])}
    if kind == "hour":
        return {"hours": rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12])}
    if kind == "sec":
        return {"seconds": rng.choice([5, 10, 15, 20, 25, 30, 30, 35, 40, 45, 50, 55])}
    if kind == "hm":
        return {"hours": rng.choice([1, 1, 2, 2, 3, 4]), "minutes": rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])}
    if kind == "ms":
        return {"minutes": rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15]), "seconds": rng.choice([5, 10, 15, 20, 30, 40, 45, 50])}
    if kind == "bigmin":
        return {"minutes": rng.choice([60, 70, 75, 80, 90, 90, 100, 105, 110, 120, 150, 180])}
    if kind == "bigsec":
        return {"seconds": rng.choice([60, 70, 75, 80, 90, 90, 100, 120, 150, 180])}
    return {"hours": 1, "minutes": rng.choice([5, 10, 20, 30]), "seconds": rng.choice([10, 15, 30])}


def comp_phrase(rng, c, form):
    units = [u for u in ("hours", "minutes", "seconds") if u in c]
    if form == "abbrev":
        if len(units) > 1 and rng.random() < 0.3:
            return "".join(f"{c[u]}{u[0]}" for u in units)          # 1h30m
        parts = []
        for u in units:
            a = rng.choice(ABBR[u])
            if a == "hour" and c[u] > 1:
                a = "hours"
            parts.append(f"{c[u]}{a}" if len(a) == 1 or rng.random() < 0.3 else f"{c[u]} {a}")
        return " ".join(parts)
    parts = []
    for u in units:
        v = c[u]
        name = u[:-1] + ("s" if v != 1 else "")
        if form == "words":
            if v == 1 and u == "hours" and rng.random() < 0.6:
                parts.append("an hour")
            elif v == 1 and u == "minutes" and rng.random() < 0.6:
                parts.append("a minute")
            else:
                parts.append(f"{nw(v, rng)} {name}")
        else:
            parts.append(f"{v} {name}")
    if len(parts) == 1:
        return parts[0]
    sep = rng.choice([" ", " and ", " and "]) if len(parts) == 2 else rng.choice([" ", ", "])
    if len(parts) == 3:
        return parts[0] + sep + parts[1] + " and " + parts[2]
    return sep.join(parts)


def dur_expr(rng, rel=False, forms=None):
    """-> (bileşenler, ifade). İfade cümlede birebir geçmeli; etiket ifadeden kurala göre (v2: söylendiği gibi)."""
    forms = dict(forms or DUR_FORMS)
    form = rng.choices(list(forms), list(forms.values()))[0]
    if form == "fraction":
        ph, c, _ = rng.choice([f for f in FRACTIONS if f[2] or not rel])
        return dict(c), ph
    c = sample_comp(rng, rel)
    if form == "words" and any(v >= 200 for v in c.values()):
        form = "digits"
    return c, comp_phrase(rng, c, form)


def gloss(c):
    return " ".join(f"{c[u]} {u}" for u in ("hours", "minutes", "seconds") if u in c)


# ============================================================================
# Spec örnekleyiciler
# ============================================================================

def reorder(obj):
    it = obj["intent"]
    out = {"intent": it, "slots": {k: obj["slots"][k] for k in SLOT_ORDER[it] if k in obj["slots"]}}
    if obj.get("missing"):
        out["missing"] = list(obj["missing"])
    return out


def mk(obj, notes, must=(), indirect_ok=False, has_num=False, category="base"):
    return {"obj": reorder(obj), "notes": list(notes), "must": list(must), "indirect_ok": indirect_ok,
            "has_num": has_num, "category": category}


def wpick(rng, d):
    return rng.choices(list(d), list(d.values()))[0]


REPEAT_PHR = {"daily": ["every day", "daily", "each day", "every single day"],
              "weekdays": ["on weekdays", "every weekday", "monday to friday", "on workdays", "weekdays only",
                           "every workday"],
              "weekends": ["on weekends", "every weekend", "saturdays and sundays", "on the weekend"],
              "once": ["just once", "only once", "one time only", "a one-off", "just this once"]}


def s_alarm(rng, cat="base", kinds=None, missing=None):
    if missing is None:
        missing = rng.random() < 0.12
    slots, notes, must = {}, [], []
    rel = False
    if not missing:
        if kinds is None and rng.random() < 0.22:
            c, ph = dur_expr(rng, rel=True)
            slots.update({"in_" + k: v for k, v in c.items()})
            notes.append(f"relative alarm: in {gloss(c)} from now (e.g. 'wake me up in ...', 'alarm in ...'); "
                         f"say the duration exactly as '{ph}'")
            must.append(ph)
            rel = True
        else:
            te = time_expr(rng, "set_alarm", kinds)
            slots.update(te["slots"])
            notes.append(te["note"])
            must += te["must"]
    if not rel and rng.random() < 0.3:
        r = rng.choices(["daily", "weekdays", "weekends", "once"], [35, 35, 20, 10])[0]
        ph = rng.choice(REPEAT_PHR[r])
        slots["repeat"] = r
        notes.append(f"repeat {r}: say '{ph}'")
        must.append(ph)
    if rng.random() < 0.22:
        lab = rng.choice(ALARM_LABELS)
        slots["label"] = lab
        notes.append(f"label '{lab}' = what the alarm is for (e.g. 'labeled {lab}', 'called {lab}', "
                     f"'for {lab}', 'my {lab} alarm')")
    if not rel and not missing and rng.random() < 0.1:
        notes.append("the user also says 'tomorrow' (an alarm has no day slot, so it is simply dropped)")
    obj = {"intent": "set_alarm", "slots": slots}
    if missing:
        obj["missing"] = ["time"]
        notes.append("the user wants an alarm but gives NO clock time and NO duration (no numbers at all)")
        if rng.random() < 0.3:
            notes.append("they may say a vague part of day like 'tomorrow morning', 'early' or 'first thing' (not a time)")
    return mk(obj, notes, must, has_num=not missing, category=cat)


def s_timer(rng, cat="base", forms=None, missing=None):
    if missing is None:
        missing = rng.random() < 0.12
    slots, notes, must = {}, [], []
    if not missing:
        c, ph = dur_expr(rng, rel=False, forms=forms)
        slots.update(c)
        notes.append(f"timer for {gloss(c)}: say the duration exactly as '{ph}'")
        must.append(ph)
        if rng.random() < 0.1:
            notes.append("phrase it WITHOUT the word 'timer' (e.g. 'count down ...', 'let me know when ... is up', "
                         "'buzz me after ...')")
    if rng.random() < (0.6 if missing else 0.35):
        lab = rng.choice(TIMER_LABELS)
        slots["label"] = lab
        notes.append(f"label '{lab}' = what the timer is for (e.g. 'a {lab} timer', 'timer for the {lab}', "
                     f"'{lab}, ...')")
    obj = {"intent": "set_timer", "slots": slots}
    if missing:
        obj["missing"] = ["duration"]
        notes.append("the user wants a timer but does NOT say how long (no number, no duration)")
    return mk(obj, notes, must, has_num=not missing, category=cat)


CANCEL_VERBS = L("""cancel, delete, remove, turn off, switch off, stop, kill, scrap, get rid of, clear, drop, forget,
nix, call off, shut off, dismiss, never mind, ditch, axe, undo""")
ALL_PHR = ["everything", "all my alarms and timers", "all alarms, timers and reminders", "every timer and alarm",
           "the whole lot", "all of my alarms and reminders", "everything you have set", "all timers and alarms"]


def s_cancel(rng, cat="base", missing=None):
    if missing is None:
        missing = rng.random() < 0.1
    slots, notes, must = {}, [], []
    verb = rng.choice(CANCEL_VERBS)
    notes.append(f"use the verb/phrase '{verb}' (or a close variant)")
    if not missing:
        t = rng.choices(["alarm", "timer", "reminder", "all"], [30, 30, 22, 18])[0]
        slots["target"] = t
        if t == "all":
            ph = rng.choice(ALL_PHR)
            notes.append(f"target all = cancel ALL kinds; say '{ph}'")
            must.append(ph)
        elif rng.random() < 0.22:
            ph = rng.choice([f"all my {t}s", f"all the {t}s", f"every {t}", f"all {t}s"])
            notes.append(f"target {t}: say '{ph}' (all of ONE kind is still target {t}, not all)")
            must.append(ph)
        else:
            notes.append(f"target {t} = the {t}")
    if slots.get("target") != "all" and rng.random() < (0.45 if missing else 0.28):
        lab = rng.choice(CANCEL_LABELS)
        slots["label"] = lab
        notes.append(f"label '{lab}' = which one (e.g. 'the {lab} {slots.get('target', 'one')}', "
                     f"'my {slots.get('target', 'thing')} about {lab}', 'the one for {lab}')")
    obj = {"intent": "cancel", "slots": slots}
    if missing:
        obj["missing"] = ["target"]
        notes.append("the user does NOT say whether it is an alarm, a timer or a reminder (e.g. 'cancel it', "
                     "'scrap that', 'never mind, kill it')")
    return mk(obj, notes, must, category=cat)


LIGHT_VERBS = {"on": L("turn on, switch on, flick on, put on, get the lights on, light up, hit, power on"),
               "off": L("turn off, switch off, kill, cut, shut off, lights out, douse, power down, flick off"),
               "dim": L("dim, lower, turn down, tone down, soften, take down a notch, bring down, make dimmer"),
               "brighten": L("brighten, turn up, crank up, bump up, raise, make brighter, more light, boost"),
               "set": L("set, put, change, make, adjust, switch")}


def s_light(rng, cat="base"):
    a = rng.choices(["on", "off", "dim", "brighten", "set"], [24, 24, 12, 12, 28])[0]
    slots, notes, must = {"action": a}, [], []
    dev = rng.choice(LIGHT_WORDS[:4] * 4 + LIGHT_WORDS)
    notes.append(f"action {a}; refer to the light(s) as '{dev}'; verb idea: '{rng.choice(LIGHT_VERBS[a])}'")
    if rng.random() < 0.68:
        slots["room"] = rng.choice(ROOMS)
        notes.append(f"room '{slots['room']}'")
    else:
        notes.append("no room is mentioned")
    has_num = False
    if a == "set":
        r = rng.random()
        if r < 0.55:
            slots["brightness"] = rng.choice(list(range(5, 101, 5)) + [1, 33, 66, 0, 100, 12, 42])
            notes.append(f"brightness {slots['brightness']} percent")
            has_num = True
            if rng.random() < 0.25:
                notes.append("phrase it as turning the lights ON at that level (a level is given, so action is set)")
        if r >= 0.55 or rng.random() < 0.15:
            slots["color"] = rng.choice(COLORS)
            notes.append(f"color '{slots['color']}' (changing only the color is action set)")
    elif a == "on" and rng.random() < 0.15:
        slots["color"] = rng.choice(COLORS)
        notes.append(f"switch on AND make them '{slots['color']}' (no brightness level -> action on)")
    return mk({"intent": "light", "slots": slots}, notes, must,
              indirect_ok=(a in ("on", "off", "dim", "brighten") and "color" not in slots), has_num=has_num, category=cat)


def s_thermo(rng, cat="base", missing=None):
    if missing is None:
        missing = rng.random() < 0.1
    slots, notes, must = {}, [], []
    dev = rng.choice(THERMO_WORDS)
    has_num = False
    if not missing:
        r = rng.random()
        if r < 0.22:
            a = rng.choice(["on", "off"])
            slots["action"] = a
            notes.append(f"action {a} = turn the '{dev}' {a} (no temperature)")
            if a == "on" and rng.random() < 0.3:
                slots["celsius"] = rng.choice([18, 19, 20, 21, 22, 23, 24, 25, 21.5])
                notes[-1] = f"turn the '{dev}' on AND set it to {slots['celsius']} degrees"
                has_num = True
        elif r < 0.6:
            slots["celsius"] = rng.choice(list(range(16, 29)) + [17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 20, 21, 22])
            notes.append(f"celsius {slots['celsius']} = set the '{dev}' to {slots['celsius']} degrees (absolute)")
            has_num = True
        else:
            d = rng.choices([1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 0.5, -0.5], [28, 28, 10, 10, 5, 5, 2, 2, 1, 1, 4, 4])[0]
            slots["delta"] = d
            if abs(d) == 1:
                notes.append(f"delta {d}: make it a bit {'warmer' if d > 0 else 'cooler'} (no amount, or 'one degree'); "
                             f"mention the '{dev}' or just warmer/cooler")
            elif abs(d) == 0.5:
                notes.append(f"delta {d}: {'raise' if d > 0 else 'lower'} the '{dev}' by half a degree")
            else:
                notes.append(f"delta {d}: {'raise' if d > 0 else 'lower'} the '{dev}' BY exactly {abs(d)} degrees "
                             "(state the amount; it is a change, not a target)")
                has_num = True
    if rng.random() < 0.3:
        slots["room"] = rng.choice(ROOMS)
        notes.append(f"room '{slots['room']}'")
    else:
        notes.append("no room is mentioned")
    obj = {"intent": "thermostat", "slots": slots}
    if missing:
        obj["missing"] = ["celsius"]
        notes.append(f"the user wants to change the '{dev}' but gives NO value, NO direction (no cold/hot/warmer/"
                     "cooler words) and NO on/off (e.g. 'adjust the thermostat', 'can you change the temp')")
    return mk(obj, notes, must, indirect_ok="delta" in slots and abs(slots["delta"]) == 1, has_num=has_num, category=cat)


MEDIA_VERBS = {"play": L("play, put on, throw on, queue up, blast, stream, spin, fire up, I wanna hear, let's hear"),
               "pause": L("pause, hold the music, pause it, hit pause, freeze the song"),
               "resume": L("resume, unpause, keep playing, carry on, continue the song, back on, start it again"),
               "stop": L("stop the music, turn the music off, enough music, kill the music, end the playback"),
               "next": L("skip, next, next track, skip this one, next song, move on to the next one"),
               "previous": L("previous, go back a song, last track, previous track, back one song"),
               "volume_up": L("louder, turn it up, crank it up, pump up the volume, volume up, raise the volume"),
               "volume_down": L("quieter, turn it down, lower the volume, volume down, bring it down a bit, softer"),
               "set_volume": L("set the volume to, volume, put the volume at, turn the volume to")}


def sample_query(rng):
    k = rng.choices(["artist", "the", "song_by", "song", "genre", "misc", "adj"], [32, 14, 12, 10, 20, 7, 5])[0]
    pool = {"artist": ARTISTS, "the": THE_BANDS, "song_by": SONGS_BY, "song": SONGS, "genre": GENRES,
            "misc": MEDIA_MISC, "adj": QUERY_ADJ}[k]
    return rng.choice(pool), k


def s_media(rng, cat="base"):
    a = rng.choices(list(MEDIA_VERBS), [40, 7, 6, 6, 9, 6, 8, 8, 12])[0]
    slots, notes, must = {"action": a}, [], []
    notes.append(f"action {a}; verb idea: '{rng.choice(MEDIA_VERBS[a])}'")
    has_num = False
    if a == "play":
        if rng.random() < 0.82:
            q, k = sample_query(rng)
            slots["query"] = q
            if k == "adj":
                notes.append(f"query '{q}': the user asks for 'something {q}' (the word 'something' is dropped)")
            elif not q.endswith("music") and k == "genre":
                notes.append(f"query '{q}': use exactly '{q}' (do NOT add the word 'music' after it)")
            else:
                notes.append(f"query '{q}' = what to play (keep every word, including a leading 'the')")
        else:
            notes.append("no specific song/artist/genre (e.g. 'play some music', 'put some tunes on')")
    if a == "set_volume":
        slots["volume"] = rng.choice(list(range(5, 101, 5)) + [12, 33, 64, 1])
        notes.append(f"volume {slots['volume']} (percent or level out of 100)")
        has_num = True
    return mk({"intent": "media", "slots": slots}, notes, must,
              indirect_ok=a in ("volume_up", "volume_down", "next", "pause"), has_num=has_num, category=cat)


REM_VERBS = L("""remind me to, don't let me forget to, reminder to, make sure I, nudge me to, ping me to,
I need a reminder to, set a reminder to, remember to tell me to, can you remind me to, give me a heads up to""")


def day_phrase(rng, d):
    if d == "today":
        return rng.choice(["today", "later today", "today"])
    if d == "tomorrow":
        return "tomorrow"
    return rng.choice([f"on {d}", d, f"this {d}", f"on {d}"])


def s_reminder(rng, cat="base", kinds=None, missing=None):
    if missing is None:
        missing = rng.random() < 0.12
    slots, notes, must = {}, [], []
    if not missing:
        slots["text"] = rng.choice(REMINDER_TEXTS)
        notes.append(f"text '{slots['text']}' = what to be reminded of (exact words, nothing appended); "
                     f"phrasing idea: '{rng.choice(REM_VERBS)}'")
    r = rng.random() if kinds is None else 0.0
    day = None
    if r < 0.36:
        te = time_expr(rng, "reminder", kinds)
        slots.update(te["slots"])
        notes.append(te["note"])
        must += te["must"]
        day = te["day"]
    elif r < 0.66:
        c, ph = dur_expr(rng, rel=True)
        slots.update({"in_" + k: v for k, v in c.items()})
        notes.append(f"relative time: in {gloss(c)} from now; say the duration exactly as '{ph}'")
        must.append(ph)
    rel = any(k in slots for k in ("in_hours", "in_minutes"))
    if day:
        slots["day"] = day
    elif not rel and (rng.random() < 0.45 or (missing and not slots)):
        d = rng.choices(DAYS, [15, 40] + [6] * 7)[0]
        slots["day"] = d
        ph = day_phrase(rng, d)
        notes.append(f"day '{d}': say '{ph}'")
        must.append(ph)
    elif not rel:
        notes.append("no day is mentioned")
    obj = {"intent": "reminder", "slots": slots}
    if missing:
        obj["missing"] = ["text"]
        notes.append("the user asks for a reminder but does NOT say what it is about")
    return mk(obj, notes, must, has_num=bool(set(slots) & {"time", "in_hours", "in_minutes"}), category=cat)


WEATHER_ASK = L("""rain, snow, umbrella, jacket, coat, sunscreen, forecast, temperature outside, wind, humidity,
storm, fog, how hot, how cold, sunny, cloudy, shorts weather, beach weather, picnic weather""")


def s_weather(rng, cat="base"):
    slots, notes, must = {}, [], []
    if rng.random() < 0.62:
        slots["location"] = rng.choice(CITIES_TR if rng.random() < 0.35 else CITIES)
        notes.append(f"location '{slots['location']}'")
    else:
        notes.append("no location is mentioned")
    if rng.random() < 0.5:
        d = rng.choices(DAYS, [25, 40] + [5] * 7)[0]
        slots["day"] = d
        ph = day_phrase(rng, d)
        notes.append(f"day '{d}': say '{ph}'")
        must.append(ph)
    elif rng.random() < 0.3:
        ph = rng.choice(["this weekend", "right now", "next week", "at the moment"])
        notes.append(f"the user says '{ph}' (not a day value, so there is no day slot)")
        must.append(ph)
    else:
        notes.append("no day is mentioned")
    notes.append(f"topic idea: {rng.choice(WEATHER_ASK)}")
    return mk({"intent": "weather", "slots": slots}, notes, must, category=cat)


# ---------------------------------------------------------------- unknown
UNK_CATS = {
    "unsupported_device": 16, "status_question": 12, "chit_chat_mention": 12, "knowledge": 8, "services": 10,
    "time_date": 6, "math": 5, "creative": 6, "greeting_routine": 8, "assistant_meta": 5, "tricky": 9,
    "cooking_question": 3,
}
STATUS_Q = ["is the {room} light on", "what's the temperature inside / in the {room}", "is my alarm set",
            "what time is my alarm", "how much time is left on the {tl} timer", "what song is this",
            "what's playing right now", "did I set a reminder about {rt}", "how bright are the {room} lights",
            "what is the thermostat set to", "are any lights still on", "how warm is it in the {room}",
            "what's the volume at", "which reminders do I have", "when does my timer go off"]


def s_unknown(rng, cat="unknown"):
    sub = wpick(rng, UNK_CATS)
    seed = rng.choice(SEED_WORDS)
    room = rng.choice(ROOMS)
    if sub == "unsupported_device":
        dev = rng.choice(DEVICES_UNSUPPORTED)
        verb = rng.choice(["turn on", "turn off", "switch on", "start", "open", "close", "lock", "set", "dim", "raise",
                           "lower", "pause", "run", "stop", "turn up", "turn down"])
        desc = (f"a command for the UNSUPPORTED device '{dev}' (verb idea '{verb}')"
                + (f", may mention the {room}" if rng.random() < 0.4 else "")
                + "; it is not a light, thermostat, music, alarm, timer or reminder command")
    elif sub == "status_question":
        q = rng.choice(STATUS_Q).format(room=room, tl=rng.choice(TIMER_LABELS), rt=rng.choice(REMINDER_TEXTS))
        desc = f"a STATUS question (asks about state, changes nothing), like: '{q}' -- rephrase it in the given style"
    elif sub == "chit_chat_mention":
        topic = rng.choice(["their alarm", "a timer", "the lights", "a song they love", "the heating bill",
                            "the weather yesterday", "a reminder they forgot", "their playlist", "the thermostat",
                            "their neighbour's music"])
        desc = (f"chit-chat that merely MENTIONS {topic} but asks for nothing (a remark, complaint, story or "
                "opinion; past tense is fine)")
    elif sub == "knowledge":
        desc = f"a general knowledge / trivia question about '{seed}' (may mention songs, heat, light or time words)"
    elif sub == "services":
        svc = rng.choice(["call someone", "text someone", "email someone", "add to the shopping list",
                          "add a calendar event", "order food", "book a taxi", "get directions", "translate a phrase",
                          "search the web", "check sports scores", "check a stock price", "buy something online",
                          "pay a bill", "post on social media"])
        desc = f"a request for an UNSUPPORTED service: {svc} (topic '{seed}')"
    elif sub == "time_date":
        desc = "asks what time/date/day it is, or how many days until something (NOT setting anything)"
    elif sub == "math":
        desc = f"a math problem or unit conversion (could involve minutes/hours/degrees; topic '{seed}')"
    elif sub == "creative":
        desc = f"asks for a joke, story, poem, riddle or fun fact about '{seed}' (not to play music)"
    elif sub == "greeting_routine":
        desc = "a greeting or social phrase: good night, good morning, I'm home, I'm off, thanks, hi, see you, love you"
    elif sub == "assistant_meta":
        desc = "about the assistant itself: name, who made it, can it hear me, are you a robot, what can you do"
    elif sub == "tricky":
        desc = ("sounds like a command but is out of scope or uses the words in another meaning: e.g. 'set the table', "
                "'play a game with me', 'light a candle', 'lighten up', 'warm up the car', 'heat up my lunch', "
                "'turn the page', 'what's a light year', 'my alarm clock is broken how do I fix it' -- invent a NEW one")
    else:
        desc = f"a cooking/how-long question, e.g. how long to boil/bake/rest something ('{seed}') -- asks for info only"
    s = mk({"intent": "unknown", "slots": {}},
           [f"category: {desc}",
            "it must NOT be a request to set an alarm/timer, cancel one, control lights, the thermostat or music, "
            "create a reminder, or ask about the weather forecast"], category=cat)
    s["sub"] = sub
    return s


# ---------------------------------------------------------------- dolaylı (indirect)
INDIRECT = {
    # anahtar: (intent, slots, durum, ağırlık) -- etiket her zaman durumu GİDEREN eylem
    "light_on": ("light", {"action": "on"}, "it's dark / they can't see / pitch black / keep tripping over things", 12),
    "light_brighten": ("light", {"action": "brighten"}, "the light is on but too weak: dim, hard to read, gloomy", 7),
    "light_dim": ("light", {"action": "dim"}, "the light is too bright / blinding / glaring / hurts their eyes", 7),
    "light_off": ("light", {"action": "off"}, "leaving the room or going to sleep, the lights are not needed (avoid the word 'off')", 6),
    "heat_up": ("thermostat", {"delta": 1}, "they feel cold: freezing, chilly, nippy, like an igloo, can see my breath, toes are ice", 12),
    "heat_down": ("thermostat", {"delta": -1}, "they feel hot: like an oven in here, a sauna, boiling, melting, sweating buckets, stuffy", 12),
    "heat_on": ("thermostat", {"action": "on"}, "cold and wants the heating started (e.g. 'brr, get the heating going', 'fire up the heat')", 4),
    "heat_off": ("thermostat", {"action": "off"}, "it's warm enough now, the heating/AC can be shut (state it casually)", 3),
    "vol_up": ("media", {"action": "volume_up"}, "they can't hear the music / it's too quiet / barely audible", 8),
    "vol_down": ("media", {"action": "volume_down"}, "the music is too loud / the baby is asleep / neighbours complain", 8),
    "next": ("media", {"action": "next"}, "they dislike the current song (boring, terrible, heard it a million times)", 6),
    "pause": ("media", {"action": "pause"}, "a brief interruption (phone ringing, someone at the door) and they want the music held", 4),
}


def s_indirect(rng, cat="indirect"):
    key = rng.choices(list(INDIRECT), [v[3] for v in INDIRECT.values()])[0]
    intent, slots, desc, _ = INDIRECT[key]
    slots = dict(slots)
    notes = [f"INDIRECT: the user only describes the situation: {desc}; do not name the action explicitly"]
    if intent in ("light", "thermostat") and rng.random() < 0.4:
        slots["room"] = rng.choice(ROOMS)
        notes.append(f"room '{slots['room']}'")
    else:
        notes.append("no room is mentioned")
    s = mk({"intent": intent, "slots": slots}, notes, category=cat)
    s["force_style"] = "indirect"
    return s


# ---------------------------------------------------------------- eksik slot
def s_missing(rng, cat="missing"):
    k = rng.choices(["alarm", "timer", "reminder", "cancel", "thermo", "light"], [18, 20, 20, 14, 12, 16])[0]
    if k == "alarm":
        return s_alarm(rng, cat, missing=True)
    if k == "timer":
        return s_timer(rng, cat, missing=True)
    if k == "reminder":
        return s_reminder(rng, cat, missing=True)
    if k == "cancel":
        return s_cancel(rng, cat, missing=True)
    if k == "thermo":
        return s_thermo(rng, cat, missing=True)
    room = rng.choice(ROOMS)
    return mk({"intent": "light", "slots": {"room": room}, "missing": ["action"]},
              [f"the user mentions the {room} light but does NOT say what to do with it (on? off? dim?), e.g. a bare "
               f"fragment like 'the {room} light please' or 'do the {room} lights'"], category=cat)


# ---------------------------------------------------------------- etiketleme kuralları (test_draft_review kararları)
def s_rules(rng, cat="rules"):
    k = rng.choice(["tonight_reminder", "every_weekday_reminder", "every_day_reminder", "mute", "color_only",
                    "brightness_on", "full_brightness", "indoor_temp", "outdoor_temp", "weekend_weather",
                    "all_of_kind", "half_seven", "military", "alarm_tomorrow", "query_adj", "query_by",
                    "reminder_turn_off", "unsupported_turn_on", "stop_alarm", "kill_ac", "all_kinds"])
    room = rng.choice(ROOMS) if rng.random() < 0.5 else None
    rs = {"room": room} if room else {}
    rn = [f"room '{room}'"] if room else ["no room is mentioned"]
    if k == "tonight_reminder":
        s = s_reminder(rng, cat, kinds={"ctx": 1}, missing=False)
        if s["obj"]["slots"].get("day") != "today":
            te_h = rng.randint(19, 23)
            m = rng.choice([0, 0, 30, 15, 45])
            p = base12(rng, te_h - 12, m, rng.choice(["digits", "words"]))
            txt = rng.choice(REMINDER_TEXTS)
            s = mk({"intent": "reminder", "slots": {"text": txt, "time": fmt_time(te_h, m), "day": "today"}},
                   [f"text '{txt}'", f"time {fmt_time(te_h, m)}: say '{p}' with the word 'tonight' (so it is PM, and in a "
                    "reminder 'tonight' also means day today)"], [p, "tonight"], category=cat)
        return s
    if k in ("every_weekday_reminder", "every_day_reminder"):
        txt = rng.choice(REMINDER_TEXTS)
        if k == "every_weekday_reminder":
            d = rng.choice(WEEKDAYS)
            return mk({"intent": "reminder", "slots": {"text": txt, "day": d}},
                      [f"text '{txt}'", f"say 'every {d}' (the word 'every' is dropped: day {d})"], [f"every {d}"], category=cat)
        ph = rng.choice(["every day", "daily", "each day"])
        return mk({"intent": "reminder", "slots": {"text": txt}},
                  [f"text '{txt}'", f"say '{ph}' (a repeat is not a day: no day slot, no time)"], [ph], category=cat)
    if k == "mute":
        return mk({"intent": "media", "slots": {"action": "set_volume", "volume": 0}},
                  [f"mute/silence the {rng.choice(['music', 'speaker', 'song', 'sound', 'audio'])} (volume 0); use "
                   "'mute' or 'silence', not the number"], category=cat)
    if k == "color_only":
        c = rng.choice(COLORS)
        return mk({"intent": "light", "slots": {"action": "set", **rs, "color": c}},
                  [f"change the light color to '{c}' only (e.g. 'make the lights {c}', 'turn the lights {c}'); "
                   "color only is action set"] + rn, category=cat)
    if k == "brightness_on":
        b = rng.choice([20, 30, 40, 50, 60, 70, 80, 25, 75])
        return mk({"intent": "light", "slots": {"action": "set", **rs, "brightness": b}},
                  [f"turn the lights ON at {b} percent (a level is given, so action is set)"] + rn, has_num=True, category=cat)
    if k == "full_brightness":
        return mk({"intent": "light", "slots": {"action": "set", **rs, "brightness": 100}},
                  ["say 'full brightness' (= brightness 100, action set)"] + rn, ["full brightness"], category=cat)
    if k == "indoor_temp":
        return mk({"intent": "unknown", "slots": {}},
                  [f"asks what the temperature is INSIDE the house{(' / in the ' + room) if room else ''} "
                   "(a status question about indoors -> unknown, not weather)"], category=cat)
    if k == "outdoor_temp":
        return mk({"intent": "weather", "slots": {}},
                  ["asks what the temperature is OUTSIDE right now (outdoor temperature -> weather, no day, no location)"],
                  category=cat)
    if k == "weekend_weather":
        ph = rng.choice(["this weekend", "right now", "at the moment", "next week"])
        loc = rng.choice(CITIES) if rng.random() < 0.5 else None
        return mk({"intent": "weather", "slots": {"location": loc} if loc else {}},
                  [f"weather question with '{ph}' (not a day value -> no day slot)"]
                  + ([f"location '{loc}'"] if loc else ["no location"]), [ph], category=cat)
    if k == "all_of_kind":
        t = rng.choice(["alarm", "timer", "reminder"])
        ph = rng.choice([f"all my {t}s", f"all the {t}s", f"all {t}s", f"every {t}"])
        return mk({"intent": "cancel", "slots": {"target": t}},
                  [f"cancel/delete '{ph}' (all of one kind -> target {t})"], [ph], category=cat)
    if k == "all_kinds":
        ph = rng.choice(ALL_PHR)
        return mk({"intent": "cancel", "slots": {"target": "all"}}, [f"cancel '{ph}' (several kinds -> target all)"],
                  [ph], category=cat)
    if k == "half_seven":
        return s_alarm(rng, cat, kinds={"british": 1}, missing=False) if rng.random() < 0.6 else \
            s_reminder(rng, cat, kinds={"british": 1}, missing=False)
    if k == "military":
        return s_alarm(rng, cat, kinds={"military": 1}, missing=False) if rng.random() < 0.7 else \
            s_reminder(rng, cat, kinds={"military": 1}, missing=False)
    if k == "alarm_tomorrow":
        s = s_alarm(rng, cat, kinds={"ampm": 1, "wake": 1, "ctx": 1}, missing=False)
        s["notes"].append("the user also says 'tomorrow' (alarm has no day slot; it is dropped)")
        return s
    if k == "query_adj":
        q = rng.choice(QUERY_ADJ)
        return mk({"intent": "media", "slots": {"action": "play", "query": q}},
                  [f"play 'something {q}' (the word 'something' is dropped; query '{q}')"], category=cat)
    if k == "query_by":
        q = rng.choice(SONGS_BY)
        return mk({"intent": "media", "slots": {"action": "play", "query": q}},
                  [f"play the song with exactly the words '{q}' (title + 'by' + artist; keep the whole phrase)"], category=cat)
    if k == "reminder_turn_off":
        txt = rng.choice([t for t in REMINDER_TEXTS if t.startswith(("turn ", "unplug", "close", "lock"))])
        return mk({"intent": "reminder", "slots": {"text": txt}},
                  [f"a reminder whose text is '{txt}' (it is a reminder, not a device command)"], category=cat)
    if k == "unsupported_turn_on":
        dev = rng.choice(DEVICES_UNSUPPORTED)
        return mk({"intent": "unknown", "slots": {}},
                  [f"turn on/off the '{dev}'{(' in the ' + room) if room else ''} (unsupported device -> unknown)"],
                  category=cat)
    if k == "stop_alarm":
        return mk({"intent": "cancel", "slots": {"target": "alarm"}},
                  ["stop/silence/shut up the ringing alarm (e.g. 'stop the alarm', 'shut that alarm up') -> cancel alarm"],
                  category=cat)
    return mk({"intent": "thermostat", "slots": {"action": "off", **rs}},
              [f"turn the {rng.choice(['ac', 'aircon', 'air conditioning', 'heating', 'heater'])} off using a slangy verb "
               "('kill', 'cut', 'shut off')"] + rn, category=cat)


def s_clock(rng, cat="clock"):
    kinds = {"british": 25, "military": 25, "ctx": 15, "bare": 15, "ampm": 10, "h24": 10, "wake": 10}
    return s_alarm(rng, cat, kinds=kinds, missing=False) if rng.random() < 0.6 else \
        s_reminder(rng, cat, kinds=kinds, missing=False)


def s_duration(rng, cat="duration"):
    forms = {"abbrev": 40, "fraction": 30, "words": 20, "digits": 10}
    r = rng.random()
    if r < 0.6:
        return s_timer(rng, cat, forms=forms, missing=False)
    rel = rng.random() < 0.4
    c, ph = dur_expr(rng, rel=True, forms=forms)
    sl = {"in_" + k: v for k, v in c.items()}
    if rel:
        return mk({"intent": "set_alarm", "slots": sl},
                  [f"relative alarm in {gloss(c)}: say the duration exactly as '{ph}' (e.g. 'wake me in ...')"], [ph],
                  has_num=True, category=cat)
    txt = rng.choice(REMINDER_TEXTS)
    return mk({"intent": "reminder", "slots": {"text": txt, **sl}},
              [f"text '{txt}'", f"relative reminder in {gloss(c)}: say the duration exactly as '{ph}'"], [ph],
              has_num=True, category=cat)


CATEGORIES = {  # kategori: (örnekleyici, ağırlık)
    "base_alarm": (s_alarm, 8), "base_timer": (s_timer, 8), "base_cancel": (s_cancel, 6), "base_light": (s_light, 10),
    "base_thermostat": (s_thermo, 7), "base_media": (s_media, 10), "base_reminder": (s_reminder, 10),
    "base_weather": (s_weather, 7), "clock": (s_clock, 7), "duration": (s_duration, 7), "indirect": (s_indirect, 6),
    "missing": (s_missing, 5), "rules": (s_rules, 8), "unknown": (s_unknown, 13),
}

# ---------------------------------------------------------------- üslup eksenleri
STYLES = {
    "plain": "natural, ordinary everyday wording",
    "slang": "casual slang, like talking to a friend ('yo', 'gonna', 'wanna', 'lemme', 'kinda', 'ya', 'dude', 'pls')",
    "filler": "spoken with hesitations/fillers ('uh', 'um', 'like', 'you know', 'so', 'okay so', 'hmm'), maybe a false start",
    "polite": "very polite ('could you please', 'would you mind', 'if it's no trouble', 'thank you')",
    "long": "long-winded and chatty, 18-35 words, explains the reason or situation but adds NO extra time, room, "
            "name, number or other detail that is not in the JSON",
    "voice": "raw voice transcript: all lowercase, no punctuation at all, run-on, like speech-to-text output",
    "british": "British English wording ('could you pop the ... on', 'cheers', 'brilliant', 'a bit nippy', 'shall')",
    "texting": "texting shorthand ('pls', 'u', 'tmrw', 'tonite', 'thx', 'b4', dropped articles); quoted phrases stay verbatim",
    "terse": "terse fragment of 2-6 words, like a note or a speaker shortcut",
    "question": "phrased as a question ('can you...', 'could you...', 'mind ...?', 'how about ...?')",
    "typo": "1-2 realistic typing mistakes in ordinary words (NEVER inside the quoted phrases/values); never mention them",
    "contractions": "heavy contractions and informal grammar ('I'd', 'it's', 'gonna', 'wanna', 'gotta', 'y'all')",
    "nonnative": "slightly non-native English: simple or slightly wrong grammar, missing articles "
                 "(e.g. 'please make light on in kitchen')",
    "frustrated": "impatient or annoyed tone ('ugh', 'seriously', 'come on', 'for the last time')",
    "context": "two short sentences: first a harmless remark about the user's day, then the request "
               "(the remark adds no slot information)",
    "indirect": "INDIRECT: describe the situation or need without naming the action (e.g. 'it's like an oven in here')",
}
STYLE_W = {"plain": 7, "slang": 8, "filler": 9, "polite": 7, "long": 7, "voice": 9, "british": 6, "texting": 8,
           "terse": 7, "question": 6, "typo": 8, "contractions": 5, "nonnative": 6, "frustrated": 3, "context": 5}
SECONDARY = ["filler", "typo", "voice", "texting", "slang", "polite", "contractions", "british"]
NUM_STYLES = {"digits": "write numbers with digits (e.g. '7', '40', '21.5')",
              "words": "write numbers as English words (e.g. 'seven', 'forty', 'twenty-one and a half')",
              "mixed": "write numbers however feels natural for the style ('40%', 'forty percent', '21 degrees')"}


def finish_spec(s, rng, sid):
    ok, reason = validate(s["obj"])
    assert ok, (s, reason)
    sl = s["obj"]["slots"]
    for k in STR_SLOTS:  # metin slot değerleri cümlede birebir geçmeli
        v = sl.get(k)
        if v and not any(norm(v) and f" {norm(v)} " in f" {norm(m)} " for m in s["must"]):
            s["must"].append(v)
    if s.get("force_style"):
        styles = [s.pop("force_style")]
        if rng.random() < 0.4:
            styles.append(rng.choice(["filler", "voice", "british", "slang", "typo", "texting"]))
    else:
        pool = dict(STYLE_W)
        if s["indirect_ok"]:
            pool["indirect"] = 8
        styles = [wpick(rng, pool)]
        if rng.random() < 0.35:
            sec = rng.choice([x for x in SECONDARY if x != styles[0]])
            if not ({styles[0], sec} & {"terse"} and sec in ("long", "context")):
                styles.append(sec)
    s["styles"] = styles
    # Saat/süre sayıları "must" ifadeleriyle sabit; sayı üslubu yalnızca serbest sayılara (parlaklık, ses, derece)
    free_num = any(k in sl for k in ("brightness", "celsius")) or sl.get("volume", 0) > 0 or \
        (isinstance(sl.get("delta"), (int, float)) and abs(sl["delta"]) >= 2)
    s["num_style"] = wpick(rng, {"digits": 45, "words": 30, "mixed": 25}) if free_num else None
    s["spec_id"] = sid
    s["intent"] = s["obj"]["intent"]
    return s


def build_spec(sid, seed):
    """Her spec_id kendi RNG'siyle -> n büyütülse de önceki spec'ler aynı kalır (devam ettirme güvenli)."""
    rng = random.Random(f"v4-{seed}-{sid}")
    cats = list(CATEGORIES)
    cat = rng.choices(cats, [CATEGORIES[c][1] for c in cats])[0]
    s = CATEGORIES[cat][0](rng, cat)
    return finish_spec(s, rng, sid)


def build_specs(n, seed=4040):
    return [build_spec(i, seed) for i in range(n)]


# ============================================================================
# Promptlar
# ============================================================================
SCHEMA_SUMMARY = """A small offline voice assistant converts an English user command into JSON.
Intents and slots:
- set_alarm: time ("HH:MM", 24h) OR in_hours/in_minutes (relative: "wake me up in 20 minutes" -> in_minutes 20), repeat (once|daily|weekdays|weekends), label
- set_timer: hours, minutes, seconds (duration COMPONENTS exactly as said), label
- cancel: target (alarm|timer|reminder|all), label
- light: action (on|off|dim|brighten|set), room, brightness (0-100, only with set), color
- thermostat: action (on|off), celsius (absolute target) OR delta (relative change), room
- media: action (play|pause|resume|stop|next|previous|volume_up|volume_down|set_volume), query (the user's words, a leading "the" is kept), volume (0-100)
- reminder: text (what to remember), time ("HH:MM") OR in_hours/in_minutes, day (today|tomorrow|weekday)
- weather: location, day
- unknown: everything else (chit-chat, questions, status questions, unsupported devices/services)
Only what the user said becomes a slot. A required slot that is not said goes into "missing" (alarm time, timer
duration, cancel target, light action, thermostat value, reminder text).
Durations are copied as said, no unit conversion: "90 minutes" -> minutes 90, "1h 30m" -> hours 1, minutes 30;
only fractions expand: "half an hour" -> minutes 30, "three quarters of an hour" -> minutes 45, "two and a half
minutes" -> minutes 2, seconds 30, "an hour and a half" / "1.5 hours" -> hours 1, minutes 30.
Clock times: 7 am = "07:00", 7 pm = "19:00", "quarter to eight" = 7:45, wake-up verbs mean morning, noon = "12:00",
midnight = "00:00". A clock time with NO am/pm and no context word is written as heard (1-12) plus "ampm":false.
Conventions:
- "tonight at 8" -> "20:00"; in a reminder "tonight" also gives day "today". Alarms have no day ("tomorrow" is dropped).
- British "half seven" = 7:30 (so "07:30" + "ampm":false when no am/pm context); military "oh six hundred" = "06:00",
  "nineteen hundred" = "19:00", "1930 hours" = "19:30" (24-hour, no flag).
- Reminders: "every monday" -> day "monday" ("every" dropped); "every day" -> no day. "this weekend", "right now",
  "next week" are not days -> no day slot.
- mute/silence -> media set_volume 0. "play something relaxing" -> query "relaxing".
- Lights: only a color -> action set; a brightness level given -> action set (even with "turn on"); switch on + color
  without a level -> on + color. "too dark"/"can't see" -> on; "too bright" -> dim.
- Thermostat: "freezing"/"chilly" -> delta 1; "boiling"/"like an oven in here" -> delta -1 (no amount -> +-1).
- Unsupported devices (TV, fan, blinds, oven, door lock, vacuum...) -> unknown. State questions (is the light on?
  temperature inside? is my alarm set?) -> unknown. Outdoor temperature -> weather.
- cancel: "all my reminders" -> target reminder (same for alarms/timers); several kinds or "everything" -> all.
- Chit-chat that only mentions alarms/lights/music -> unknown."""

GEN_SYSTEM = SCHEMA_SUMMARY + """

Your job: for each item, write ONE realistic thing a real user might say or type to the assistant that maps EXACTLY
to the target JSON. Rules:
- Every slot value must be expressed; add NOTHING that would become another slot (no extra room, time, day, label,
  song, place, number).
- Each phrase listed under "must contain" must appear verbatim (capitalization may change). Do not reword it.
- Follow the style; make it sound like a genuine person, not a template. Vary openings and word order a lot.
- Never write JSON, slot names or technical words (delta, in_minutes, set_volume, label, ampm, intent).
- The reminder text must appear as a complete phrase with nothing appended to it.
Examples of the variety wanted:
{"intent":"light","slots":{"action":"on","room":"pantry"}} voice -> can you put the pantry light on i cant see a thing in there
{"intent":"set_timer","slots":{"hours":1,"minutes":15,"label":"lamb"}} texting, must '1h 15m' -> lamb timer 1h 15m pls
{"intent":"thermostat","slots":{"delta":-1}} indirect+british -> blimey it's like a sauna in here
{"intent":"set_alarm","slots":{"time":"07:30","ampm":false}} british, must 'half seven' -> could you set an alarm for half seven, cheers
{"intent":"reminder","slots":{"text":"ring the vet","time":"20:00","day":"today"}} filler, must 'eight','tonight' -> um remind me to ring the vet at like eight tonight
{"intent":"unknown","slots":{}} chit-chat -> lol that playlist has been stuck in my head all week
Output only the user's words, in English, no quotes or explanations."""

JUDGE_SYSTEM = SCHEMA_SUMMARY + """

You are a strict annotator. For each numbered item you get a user sentence and a candidate JSON. Answer true only if
the JSON is EXACTLY the correct annotation of the sentence under the rules and conventions above: right intent,
every slot value right (times, numbers, duration components as said, actions; for indirect sentences the action must
FIX the situation), no slot missing that the sentence mentions, no slot present that it does not mention, and
"missing" right. Typos, slang, fillers, missing punctuation and informal grammar are fine and must NOT cause false.
Answer false if the sentence is ambiguous between intents, not English, or adds a room/label/day/time/song/place
that the JSON lacks."""


def describe(s):
    lines = [f"  target JSON: {dumps(s['obj'])}"]
    lines += [f"  meaning: {n}" for n in s["notes"]]
    if s["must"]:
        lines.append("  must contain (verbatim): " + "; ".join(f'"{m}"' for m in s["must"]))
    lines.append("  style: " + " + ".join(STYLES[x] for x in s["styles"]))
    if s["num_style"]:
        lines.append(f"  numbers: {NUM_STYLES[s['num_style']]}")
    return "\n".join(lines)


def gen_user_prompt(batch):
    u = "\n\n".join(f"Item {i + 1}:\n{describe(s)}" for i, s in enumerate(batch))
    return u + f"\n\nReturn JSON: {{\"sentences\": [ ... exactly {len(batch)} strings, item 1 first ... ]}}"


def gen_format(n):
    return {"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"},
                                                           "minItems": n, "maxItems": n}}, "required": ["sentences"]}


def judge_user_prompt(pairs):
    u = "\n".join(f"{i + 1}. sentence: {t!r}\n   JSON: {j}" for i, (t, j) in enumerate(pairs))
    return u + f"\n\nReturn JSON: {{\"verdicts\": [ ... exactly {len(pairs)} booleans ... ]}}"


def judge_format(n):
    return {"type": "object", "properties": {"verdicts": {"type": "array", "items": {"type": "boolean"},
                                                          "minItems": n, "maxItems": n}}, "required": ["verdicts"]}


# ============================================================================
# Ollama istemcisi (zaman aşımı / bağlantı hatasında yeniden dener)
# ============================================================================
class Ollama:
    def __init__(self, url, model, num_ctx=4096, timeout=300, retries=3, keep_alive="60m"):
        self.url = url.rstrip("/")
        self.model, self.num_ctx, self.timeout, self.retries, self.keep_alive = model, num_ctx, timeout, retries, keep_alive
        host = urllib.parse.urlparse(self.url).hostname or ""
        # yerel sunucu: sistem proxy ayarlarını atla (proxy üzerinden zaman aşımı çalışmayabiliyor)
        self.opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
                       if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") else urllib.request.build_opener())

    def ping(self):
        with self.opener.open(self.url + "/api/tags", timeout=10) as r:
            tags = json.loads(r.read())
        return [m.get("name") for m in tags.get("models", [])]

    def chat(self, system, user, fmt, temperature, num_predict):
        body = {"model": self.model, "stream": False, "think": False, "format": fmt, "keep_alive": self.keep_alive,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "top_p": 0.95, "num_ctx": self.num_ctx,
                            "num_predict": num_predict, "seed": random.randint(0, 2 ** 31)}}
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url + "/api/chat", data=data,
                                             headers={"Content-Type": "application/json"})
                with self.opener.open(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                st = {"eval": out.get("eval_count", 0), "prompt": out.get("prompt_eval_count", 0),
                      "eval_ns": out.get("eval_duration", 0)}
                return out["message"]["content"], st
            except Exception as e:  # noqa: BLE001  (timeout, bağlantı, 5xx, bozuk JSON)
                last = e
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"ollama: {type(last).__name__}: {last}")


def process_batch(llm, batch):
    """Bir batch için üretim + doğrulama. -> (kayıtlar, istatistik)."""
    st = Counter()
    try:
        content, s1 = llm.chat(GEN_SYSTEM, gen_user_prompt(batch), gen_format(len(batch)), 0.9, 90 * len(batch) + 64)
        st.update(s1)
        sents = json.loads(content)["sentences"]
        if not isinstance(sents, list) or len(sents) != len(batch):
            raise ValueError("sentence count mismatch")
    except Exception as e:  # noqa: BLE001
        return [dict(spec_id=s["spec_id"], error=f"gen: {str(e)[:200]}") for s in batch], st
    sents = [str(t).strip().strip('"').strip() for t in sents]
    pairs = [(t, dumps(s["obj"])) for t, s in zip(sents, batch)]
    try:
        content, s2 = llm.chat(JUDGE_SYSTEM, judge_user_prompt(pairs), judge_format(len(batch)), 0.0, 16 * len(batch) + 32)
        st.update(s2)
        verdicts = json.loads(content)["verdicts"]
        if len(verdicts) != len(batch):
            verdicts = [None] * len(batch)
    except Exception:  # noqa: BLE001
        verdicts = [None] * len(batch)
    recs = []
    for s, t, v in zip(batch, sents, verdicts):
        recs.append(dict(spec_id=s["spec_id"], text=t, json=dumps(s["obj"]), intent=s["intent"], category=s["category"],
                         sub=s.get("sub"), styles=s["styles"], num_style=s["num_style"], must=s["must"],
                         judge=v if isinstance(v, bool) else None))
    return recs, st


def load_done(path):
    done = set()
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # yarıda kesilmiş satır -> o spec yeniden üretilir
                if "error" not in r:
                    done.add(r["spec_id"])
    return done


def run_gen(args, llm, log=print):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "raw_v4.jsonl"
    logf = open(out_dir / "gen_v4.log", "a", encoding="utf-8")

    def logp(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        log(line)
        logf.write(line + "\n")
        logf.flush()

    specs = build_specs(args.n, args.seed)
    done = load_done(raw)
    if raw.exists() and raw.stat().st_size:
        with open(raw, "rb") as fb:                      # süreç yazarken öldürüldüyse son satır yarım kalır:
            fb.seek(-1, os.SEEK_END)                     # yeni kayıtlar ona yapışmasın diye satır sonu ekle
            last = fb.read(1)
        if last != b"\n":
            with open(raw, "a", encoding="utf-8") as fa:
                fa.write("\n")
    todo = [s for s in specs if s["spec_id"] not in done]
    random.Random(args.seed + 1).shuffle(todo)            # batch içinde intent karışık
    if args.limit:
        todo = todo[:args.limit]
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    logp(f"start: specs {len(specs)}, already done {len(done)}, todo {len(todo)}, batch {args.batch}, "
         f"workers {args.workers}, model {getattr(llm, 'model', '?')}")
    lock = threading.Lock()
    t0 = time.time()
    agg = Counter()
    next_log = args.log_every
    with open(raw, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process_batch, llm, b) for b in batches]
        try:
            for fut in cf.as_completed(futs):
                recs, st = fut.result()
                with lock:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    agg.update(st)
                    agg["items"] += len(recs)
                    agg["err"] += sum("error" in r for r in recs)
                    agg["judged"] += sum(r.get("judge") is not None for r in recs)
                    agg["yes"] += sum(r.get("judge") is True for r in recs)
                if agg["items"] >= next_log or agg["items"] == len(todo):
                    next_log += args.log_every
                    el = max(1e-6, time.time() - t0)
                    rate = agg["items"] / el
                    eta = (len(todo) - agg["items"]) / rate if rate else 0
                    logp(f"{agg['items']}/{len(todo)} items | {rate * 3600:.0f} items/h | ETA {eta / 3600:.2f} h | "
                         f"errors {agg['err']} | judge yes {100 * agg['yes'] / max(1, agg['judged']):.0f}% | "
                         f"out tok/s {agg['eval'] / el:.1f} | prompt tok/item {agg['prompt'] / max(1, agg['items']):.0f}")
        except KeyboardInterrupt:
            for fu in futs:
                fu.cancel()
            logp("interrupted; rerun the same command to resume")
            raise
    logp(f"done: {time.time() - t0:.0f} s, items {agg['items']}, errors {agg['err']} (rerun to retry errors)")
    logf.close()
    return agg


def cmd_gen(args):
    llm = Ollama(args.url, args.model, args.num_ctx, args.timeout, args.retries)
    for i in range(30):
        try:
            names = llm.ping()
            if not any(n == args.model or n.split(":")[0] == args.model for n in names):
                print(f"WARNING: model {args.model} not in ollama list {names}; run: ollama pull {args.model}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"waiting for ollama at {args.url} ({e})")
            time.sleep(10)
    else:
        sys.exit("ollama not reachable")
    run_gen(args, llm)


# ============================================================================
# Kural filtreleri (finalize ve gürültü artırımı ortak kullanır)
# ============================================================================
CANON = {"tonite": "tonight", "tmrw": "tomorrow", "tmr": "tomorrow", "tmrrw": "tomorrow", "2moro": "tomorrow",
         "2morrow": "tomorrow", "tomoro": "tomorrow", "tomorow": "tomorrow", "tommorow": "tomorrow",
         "tommorrow": "tomorrow", "2day": "today", "2nite": "tonight"}


def norm(t):
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t.lower().replace("’", "'").replace("'", ""))).strip()
    return " ".join(CANON.get(w, w) for w in t.split())


STYLE_LEAK = re.compile(r"\b(typ(?:p\w*|o\w*|ed|ing|e it)|mistyp\w*|misspel\w*|punctuation|spell\w*|lowercase|"
                        r"transcript|fillers?)\b|typo'd", re.I)
AMPM_CTX = re.compile(r"(?<![a-z])(a\.?m\.?|p\.?m\.?)(?![a-z])|\b(morning|afternoon|evening|tonight|tonite|night|noon|"
                      r"midnight|midday|wake|waking|woke|woken|get up|get me up|getting up)\b", re.I)
H24 = re.compile(r"\b(1[3-9]|2[0-3]|00)[:.]?[0-5]\d\b|\b0\d[:.]?[0-5]\d\b|\b(thirteen|fourteen|fifteen|sixteen|"
                 r"seventeen|eighteen|nineteen|twenty)\b", re.I)
# askeri söyleyiş: "oh six hundred", "nineteen hundred", "1930 hours", "0600"
MIL = re.compile(r"\bhundred\b|\b\d{3,4}\s*(hours|hrs)\b|\b0\d[0-5]\d\b|"
                 r"\b(oh|zero)\s+(one|two|three|four|five|six|seven|eight|nine)\s+"
                 r"(hundred|ten|fifteen|twenty|thirty|forty|fifty)", re.I)


def ampm_issue(text, obj):
    """am/pm kuralı ile cümlenin tutarlılığı (v2'deki kontrol + askeri saat + 'tonite')."""
    sl = obj.get("slots", {})
    if "time" not in sl:
        return None
    ctx = AMPM_CTX.search(text)
    if sl.get("ampm") is False:
        return "ampm_flag_but_context" if (ctx or MIL.search(text)) else None
    if sl["time"] in ("00:00", "12:00"):
        return None
    if not ctx and not H24.search(text) and not MIL.search(text):
        return "ampm_missing_flag"
    return None


def day_issue(text, obj):
    it, sl = obj["intent"], obj["slots"]
    if it not in ("reminder", "weather") or any(k in sl for k in ("in_hours", "in_minutes")):
        return None
    low = " " + norm(text) + " "
    said = [d for d in DAYS if f" {d} " in low]
    if said and sl.get("day") not in said:
        return "day_said_not_in_slot"
    if "day" in sl and sl["day"] not in said and not (sl["day"] == "today" and " tonight " in low):
        return "day_slot_not_said"
    if it == "reminder" and " tonight " in low and "day" not in sl:
        return "tonight_without_day"
    return None


def rule_checks(text, obj, must):
    if not text:
        return "empty"
    if len(text.split()) > 45:
        return "too_long"
    if "{" in text or '"intent"' in text:
        return "json_leak"
    if STYLE_LEAK.search(text):
        return "style_instruction_leak"
    nt = " " + norm(text) + " "
    for k in STR_SLOTS:
        v = obj["slots"].get(k)
        if v and f" {norm(v)} " not in nt:
            return "slot_value_not_in_text"
    for p in must or []:
        if f" {norm(p)} " not in nt:
            return "phrase_missing"
    return ampm_issue(text, obj) or day_issue(text, obj)


# ============================================================================
# Etiket koruyan gürültü artırımı
# ============================================================================
FILLERS = ["uh", "um", "like", "you know", "so", "okay so", "hmm", "er", "well", "erm", "uhh", "umm", "i mean"]
NUMWORDS = set(ONES) | set(TENS[2:]) | {"hundred", "half", "quarter", "quarters", "oh", "zero", "a", "an", "and",
                                       "couple", "dozen", "past", "to", "till", "after", "o'clock", "oclock"}
UNITWORDS = {"h", "hr", "hrs", "hour", "hours", "m", "min", "mins", "minute", "minutes", "s", "sec", "secs", "second",
             "seconds", "percent", "degree", "degrees", "celsius", "%"}
CUEWORDS = {"am", "pm", "a.m.", "p.m.", "morning", "afternoon", "evening", "night", "tonight", "tonite", "noon",
            "midnight", "midday", "wake", "waking", "get", "up", "every", "weekday", "weekdays", "weekend", "weekends",
            "daily", "once", "today", "tomorrow", "in", "at", "by", "for", "from", "now"} | set(DAYS) | set(CANON)
PROTECT = NUMWORDS | UNITWORDS | CUEWORDS
KEYB = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
                             ["w", "qe", "wr", "et", "ry", "tu", "yi", "uo", "ip", "o", "s", "ad", "sf", "dg", "fh", "gj",
                              "hk", "jl", "k", "x", "zc", "xv", "cb", "vn", "bm", "n"])}


def _spans(text, phrases):
    low = text.lower()
    out = []
    for p in phrases:
        p = p.lower().strip()
        if not p:
            continue
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(p).replace(r"\ ", r"[\s,]+") + r"(?![a-z0-9])", low):
            out.append(m.span())
    return out


def _tokens(text):
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]


def _protected(text, obj, must):
    phrases = [v for k, v in obj["slots"].items() if k in STR_SLOTS] + list(must or [])
    spans = _spans(text, phrases)
    prot = []
    for a, b, tok in _tokens(text):
        core = re.sub(r"^[^\w%]+|[^\w%.]+$", "", tok.lower())
        p = (any(a < e and s < b for s, e in spans) or core in PROTECT or core.rstrip(".") in PROTECT
             or bool(re.search(r"\d", tok)))
        prot.append(p)
    return prot


def _typo(word, rng):
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "double", "near"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    c = word[i].lower()
    return word[:i] + (rng.choice(KEYB[c]) if c in KEYB else c) + word[i + 1:]


def augment(text, obj, must, rng, ops=None):
    """Etiketi koruyan gürültü. -> (yeni metin, uygulanan işlemler) ya da (None, neden)."""
    ops = ops or rng.sample(["voice", "filler", "typo"], k=rng.choice([1, 1, 2]))
    toks = [t for _, _, t in _tokens(text)]
    prot = _protected(text, obj, must)
    if "typo" in ops:
        cand = [i for i, t in enumerate(toks) if not prot[i] and re.fullmatch(r"[A-Za-z]{4,}[,.!?]?", t)]
        if not cand:
            return None, "no_typo_slot"
        for i in rng.sample(cand, k=min(len(cand), rng.choice([1, 1, 2]))):
            m = re.fullmatch(r"([A-Za-z]+)([,.!?]?)", toks[i])
            w = _typo(m.group(1), rng)
            if w.lower() in PROTECT or w.lower() == m.group(1).lower():
                continue
            toks[i] = w + m.group(2)
    if "filler" in ops:
        ok = [i for i in range(len(toks) + 1) if i == 0 or not (prot[i - 1] and (i == len(toks) or prot[i]))]
        i = rng.choice(ok)
        f = rng.choice(FILLERS)
        if i == 0:
            toks.insert(0, f.capitalize() + "," if rng.random() < 0.5 else f)
        else:
            toks.insert(i, f + ("," if rng.random() < 0.3 else ""))
        prot.insert(i, False)
    if "voice" in ops:
        new = []
        for t, p in zip(toks, prot + [False] * (len(toks) - len(prot))):
            t = t.lower().replace("%", " percent")
            if p and re.search(r"\d", t):
                t = re.sub(r"^[^\w]+|[,!?;\"]+$|(?<=\d)\.$", "", t)
            elif not p:
                t = re.sub(r"[,.!?;:\"()\[\]]", "", t)
            else:
                t = re.sub(r"[,!?;\"()]+$", "", t)
            if t:
                new.append(t)
        toks = new
    out = re.sub(r"\s+", " ", " ".join(toks)).strip()
    if not out or out == text:
        return None, "unchanged"
    why = rule_checks(out, obj, must)
    if why:
        return None, "aug_" + why
    return out, "+".join(sorted(ops))


# ============================================================================
# Test sızıntısı filtresi (referans dosyaların içeriği ASLA yazdırılmaz; yalnızca sayılar)
# ============================================================================
def read_ref_texts(paths):
    """jsonl ("text"/"sentence"/"input" alanı) ya da düz metin (satırın ilk alanı). Yalnızca SAYILAR yazdırılır."""
    texts = []
    for p in paths or []:
        n0, skipped = len(texts), 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(("#", "|---")):
                    continue
                if line.startswith("{"):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    t = r.get("text") or r.get("sentence") or r.get("input")
                else:
                    t = re.split(r"\t| \| | -> | → ", line.strip("| "))[0]
                if t:
                    texts.append(t)
                else:
                    skipped += 1
        print(f"leak ref {Path(p).name}: {len(texts) - n0} texts loaded, {skipped} lines without a text field")
    return texts


class Leak:
    def __init__(self, ref_texts, jacc=0.8, min_tok=6):
        self.exact = {norm(t) for t in ref_texts}
        self.sets = [set(norm(t).split()) for t in ref_texts]
        self.jacc, self.min_tok = jacc, min_tok
        self.inv = defaultdict(set)
        for i, s in enumerate(self.sets):
            for w in s:
                self.inv[w].add(i)

    def check(self, text):
        n = norm(text)
        if n in self.exact:
            return "leak_exact"
        s = set(n.split())
        if len(s) < self.min_tok:
            return None
        cnt = Counter()
        for w in s:
            for i in self.inv.get(w, ()):
                cnt[i] += 1
        for i, inter in cnt.items():
            if len(self.sets[i]) >= self.min_tok and inter / (len(s) + len(self.sets[i]) - inter) >= self.jacc:
                return "leak_near"
        return None


# ============================================================================
# finalize (PC): v2 + yeni -> v4 train/val + istatistik
# ============================================================================
def _read_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _load_clean_v2(mode):
    if mode == "off":
        return None
    try:
        from convert_v2 import clean_v2  # noqa: PLC0415  (PC: train/ altında)
        return clean_v2
    except Exception as e:  # noqa: BLE001
        if mode == "on":
            raise
        print(f"note: convert_v2.clean_v2 not available ({type(e).__name__}); skipping that extra filter")
        return None


def run_finalize(args):
    rng = random.Random(args.seed)
    clean_v2 = _load_clean_v2(args.clean_v2)
    leak = Leak(read_ref_texts(args.leak_ref), args.leak_jaccard) if args.leak_ref else None
    stats = []
    add = lambda sec, k, v: stats.append((sec, k, v))  # noqa: E731
    drops, leak_cnt = Counter(), Counter()
    seen = set()

    def take_old(path, split):
        kept = []
        for r in _read_jsonl(path):
            nt = norm(r["text"])
            if nt in seen:
                drops["v2_duplicate"] += 1
                continue
            if leak:
                lk = leak.check(r["text"])
                if lk:
                    leak_cnt[f"v2_{split}_{lk}"] += 1
                    continue
            seen.add(nt)
            kept.append({"text": r["text"], "json": r["json"], "intent": r["intent"]})
        return kept

    old_train = take_old(args.v2_train, "train") if args.v2_train else []
    old_val = take_old(args.v2_val, "val") if args.v2_val else []

    by_id = {}
    n_raw_lines = 0
    for p in args.raw:
        for r in _read_jsonl(p):
            n_raw_lines += 1
            key = (p, r["spec_id"]) if args.raw_separate_ids else r["spec_id"]
            if "error" in r and key in by_id and "error" not in by_id[key]:
                continue
            by_id[key] = r
    new = []
    gen_cat, gen_style = Counter(), Counter()
    for key in sorted(by_id, key=str):
        r = by_id[key]
        if "error" in r:
            drops["llm_error"] += 1
            continue
        gen_cat[r.get("category")] += 1
        t = r["text"].strip().strip('"').strip()
        obj = json.loads(r["json"])
        ok, _ = validate(obj)
        if not ok:
            drops["schema_invalid"] += 1
            continue
        why = rule_checks(t, obj, r.get("must"))
        if why:
            drops[why] += 1
            continue
        if r.get("judge") is not True:
            drops["judge_rejected" if r.get("judge") is False else "judge_error"] += 1
            continue
        if clean_v2:
            o2, why, _ = clean_v2(t, obj, from_v1=False)
            if why:
                drops["cv2_" + why] += 1
                continue
            obj = o2
        nt = norm(t)
        if nt in seen:
            drops["duplicate"] += 1
            continue
        if leak:
            lk = leak.check(t)
            if lk:
                leak_cnt["new_" + lk] += 1
                continue
        seen.add(nt)
        new.append(dict(text=t, json=dumps(obj), intent=obj["intent"], obj=obj, must=r.get("must") or [],
                        category=r.get("category"), styles=r.get("styles") or [], src="v4_llm"))
    # unknown payı üst sınırı (hakem unknown'u nadiren reddeder)
    unk = [r for r in new if r["intent"] == "unknown"]
    oth = [r for r in new if r["intent"] != "unknown"]
    max_unk = int(args.unknown_max_frac * len(oth) / (1 - args.unknown_max_frac))
    if len(unk) > max_unk:
        rng.shuffle(unk)
        drops["unknown_downsampled"] += len(unk) - max_unk
        unk = unk[:max_unk]
    new = oth + unk
    rng.shuffle(new)
    # yeni val: intent'e göre tabakalı, artırımdan ÖNCE ayrılır (val'in gürültülü kopyası train'e düşmesin)
    by_int = defaultdict(list)
    for r in new:
        by_int[r["intent"]].append(r)
    n_val = min(args.val_new, len(new) // 5)
    val_new = []
    for it, rows in by_int.items():
        val_new += rows[:round(n_val * len(rows) / max(1, len(new)))]
    vid = {id(r) for r in val_new}
    train_new = [r for r in new if id(r) not in vid]
    if args.max_new_train and len(train_new) > args.max_new_train:
        drops["train_cap"] += len(train_new) - args.max_new_train
        train_new = train_new[:args.max_new_train]
    # gürültü artırımı (yalnızca yeni train örnekleri)
    aug, aug_ops, aug_fail = [], Counter(), Counter()
    for r in rng.sample(train_new, k=int(args.aug_frac * len(train_new))):
        t2, info = augment(r["text"], r["obj"], r["must"], rng)
        if t2 is None:
            aug_fail[info] += 1
            continue
        if clean_v2:
            _, why, _ = clean_v2(t2, r["obj"], from_v1=False)
            if why:
                aug_fail["cv2_" + why] += 1
                continue
        n2 = norm(t2)
        if n2 in seen:
            aug_fail["duplicate"] += 1
            continue
        if leak and leak.check(t2):
            leak_cnt["aug_" + leak.check(t2)] += 1
            continue
        seen.add(n2)
        aug_ops[info] += 1
        aug.append(dict(r, text=t2, src="v4_aug"))
    train = old_train + [{"text": r["text"], "json": r["json"], "intent": r["intent"]} for r in train_new + aug]
    val = old_val + [{"text": r["text"], "json": r["json"], "intent": r["intent"]} for r in val_new]
    rng.shuffle(train)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "new_meta.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for split, rows in (("train", train_new), ("train_aug", aug), ("val", val_new)):
            for r in rows:
                f.write(json.dumps({"split": split, "src": r["src"], "category": r["category"], "styles": r["styles"],
                                    "text": r["text"], "json": r["json"]}, ensure_ascii=False) + "\n")
    # istatistik
    add("total", "raw_lines", n_raw_lines)
    add("total", "specs_in_raw", len(by_id))
    add("total", "v2_train_kept", len(old_train))
    add("total", "v2_val_kept", len(old_val))
    add("total", "new_kept", len(new))
    add("total", "new_train", len(train_new))
    add("total", "new_train_aug", len(aug))
    add("total", "new_val", len(val_new))
    add("total", "v4_train", len(train))
    add("total", "v4_val", len(val))
    add("total", "leak_ref_texts", len(leak.exact) if leak else 0)
    add("total", "clean_v2_used", int(bool(clean_v2)))
    for k, v in drops.most_common():
        add("dropped_reason", k, v)
    for k, v in sorted(leak_cnt.items()):
        add("leak", k, v)
    for k, v in aug_ops.most_common():
        add("aug_ops", k, v)
    for k, v in aug_fail.most_common():
        add("aug_fail", k, v)
    kept_cat = Counter(r["category"] for r in new)
    for k in sorted(gen_cat, key=str):
        add("category_generated", k, gen_cat[k])
        add("category_kept", k, kept_cat.get(k, 0))
    for r in new:
        for s in r["styles"]:
            gen_style[s] += 1
    for k, v in gen_style.most_common():
        add("style_kept", k, v)
    for name, rows in (("v4_train", train), ("new", new)):
        ic = Counter(r["intent"] for r in rows)
        for k in SLOT_ORDER:
            add(f"intent_count_{name}", k, ic.get(k, 0))
    for name, rows in (("v2", old_train + old_val), ("new", new)):
        vals = defaultdict(set)
        for r in rows:
            for k, v in json.loads(r["json"])["slots"].items():
                if k in STR_SLOTS:
                    vals[k].add(v)
        for k in STR_SLOTS:
            add(f"unique_values_{name}", k, len(vals[k]))
        wc = [len(r["text"].split()) for r in rows] or [0]
        add(f"words_{name}", "mean", round(sum(wc) / len(wc), 2))
        add(f"words_{name}", "max", max(wc))
        add(f"lowercase_pct_{name}", "pct", round(100 * sum(r["text"] == r["text"].lower() for r in rows) / max(1, len(rows)), 1))
    nm = sum('"missing"' in r["json"] for r in new)
    add("missing", "new_pct", round(100 * nm / max(1, len(new)), 2))
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerows(stats)
    for s in stats:
        print(*s, sep=",")
    return dict(train=train, val=val, new=new, aug=aug, drops=drops, leak=leak_cnt, stats=stats)


# ============================================================================
# Yardımcı komutlar: show, promptstats, selftest
# ============================================================================
def cmd_show(args):
    specs = build_specs(args.start + args.k, args.seed)[args.start:]
    print("=" * 30, "GEN SYSTEM", len(GEN_SYSTEM), "chars")
    print(GEN_SYSTEM)
    print("=" * 30, "GEN USER")
    print(gen_user_prompt(specs))
    print("=" * 30, "JUDGE USER (sentences are placeholders)")
    print(judge_user_prompt([("<sentence>", dumps(s["obj"])) for s in specs]))


def cmd_promptstats(args):
    specs = build_specs(args.n, args.seed)
    gu = [len(gen_user_prompt(specs[i:i + args.batch])) for i in range(0, len(specs), args.batch)]
    per_item = [len(describe(s)) for s in specs]
    ju = [len(judge_user_prompt([("x" * 70, dumps(s["obj"])) for s in specs[i:i + args.batch]]))
          for i in range(0, len(specs), args.batch)]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    print(f"specs {len(specs)}, batch {args.batch}")
    print(f"gen system chars {len(GEN_SYSTEM)}, judge system chars {len(JUDGE_SYSTEM)}")
    print(f"gen user chars/batch: mean {sum(gu) / len(gu):.0f}, p95 {q(gu, .95)}, max {max(gu)}")
    print(f"per-item description chars: mean {sum(per_item) / len(per_item):.0f}, max {max(per_item)}")
    print(f"judge user chars/batch (70-char sentences): mean {sum(ju) / len(ju):.0f}, max {max(ju)}")
    mx = len(GEN_SYSTEM) + max(gu)
    print(f"max gen prompt chars {mx} ~ {mx / 3.6:.0f} tokens (chars/3.6 heuristic) + output <= {90 * args.batch + 64} tokens")
    cats = Counter(s["category"] for s in specs)
    print("categories:", dict(cats.most_common()))
    print("intents:", dict(Counter(s["intent"] for s in specs).most_common()))
    print("styles:", dict(Counter(x for s in specs for x in s["styles"]).most_common()))
    print("missing %:", round(100 * sum("missing" in s["obj"] for s in specs) / len(specs), 1))
    vals = defaultdict(set)
    for s in specs:
        for k, v in s["obj"]["slots"].items():
            if k in STR_SLOTS:
                vals[k].add(v)
    print("unique slot values:", {k: len(v) for k, v in vals.items()})


class FakeLLM:
    """Model çağrısı yapmayan sahte Ollama: promptu ayrıştırıp 'must' ifadelerinden cümle kurar."""
    model = "fake"
    PFX = {"set_alarm": "set an alarm", "set_timer": "set a timer for", "cancel": "cancel the", "light": "lights",
           "thermostat": "thermostat", "media": "music", "reminder": "remind me to", "weather": "weather",
           "unknown": "tell me something about"}

    def __init__(self, fail_calls=(), judge_false_every=7):
        self.calls = 0
        self.fail_calls = set(fail_calls)
        self.jf = judge_false_every
        self.lock = threading.Lock()

    def chat(self, system, user, fmt, temperature, num_predict):
        with self.lock:
            self.calls += 1
            c = self.calls
        if c in self.fail_calls:
            raise RuntimeError("ollama: TimeoutError: fake timeout")
        if "sentences" in fmt["properties"]:
            assert system == GEN_SYSTEM and temperature > 0
            items = re.split(r"\n\nItem \d+:\n|^Item \d+:\n", user)[1:]
            sents = []
            for it in items:
                obj = json.loads(re.search(r"target JSON: (\{.*\})", it).group(1))
                mline = re.search(r"must contain \(verbatim\): (.*)", it)
                musts = re.findall(r'"([^"]*)"', mline.group(1)) if mline else []
                pre = self.PFX[obj["intent"]]
                if "tonight" in musts and obj["intent"] == "reminder":
                    pass
                if obj["intent"] == "set_alarm" and "wake-up verb" in it:
                    pre = "wake me up at"
                sents.append(" ".join([pre] + musts) + ("" if c % 2 else " please"))
            n = fmt["properties"]["sentences"]["minItems"]
            assert len(sents) == n, (len(sents), n)
            return json.dumps({"sentences": sents}), {"eval": 20 * n, "prompt": len(system + user) // 4, "eval_ns": 1}
        n = fmt["properties"]["verdicts"]["minItems"]
        assert system == JUDGE_SYSTEM and temperature == 0.0
        assert len(re.findall(r"^\d+\. sentence:", user, re.M)) == n
        return json.dumps({"verdicts": [(i + c) % self.jf != 0 for i in range(n)]}), {"eval": 3 * n, "prompt": 100, "eval_ns": 1}


def cmd_selftest(args):  # noqa: C901
    n_ok = 0

    def check(cond, msg):
        nonlocal n_ok
        if not cond:
            raise AssertionError(msg)
        n_ok += 1

    # 1. sampler: hepsi şemaya uygun (finish_spec içinde assert), çeşitlilik, deterministik devam
    specs = build_specs(4000, 7)
    check(len(specs) == 4000, "spec count")
    check(build_spec(123, 7) == specs[123], "per-id determinism")
    check(build_specs(50, 7) == specs[:50], "prefix stable when n grows")
    for s in specs:
        ok, why = validate(s["obj"])
        check(ok, f"invalid spec {s['obj']} {why}")
        sl = s["obj"]["slots"]
        for k in STR_SLOTS:
            if k in sl:
                check(any(f" {norm(sl[k])} " in f" {norm(m)} " for m in s["must"]), f"slot not in must {s}")
        if sl.get("ampm") is False:
            check(1 <= int(sl["time"][:2]) <= 12, "ampm hour")
            check(not any(AMPM_CTX.search(m) or MIL.search(m) for m in s["must"]), f"ampm must has ctx {s['must']}")
    vals = defaultdict(set)
    for s in specs:
        for k, v in s["obj"]["slots"].items():
            if k in STR_SLOTS:
                vals[k].add(v)
    check(len(vals["room"]) > 100 and len(vals["location"]) > 90 and len(vals["text"]) > 150
          and len(vals["query"]) > 90 and len(vals["color"]) > 40, f"vocab breadth {[(k, len(v)) for k, v in vals.items()]}")
    intents = Counter(s["intent"] for s in specs)
    check(all(intents[i] > 100 for i in SLOT_ORDER), f"intent coverage {intents}")
    check(sum("missing" in s["obj"] for s in specs) > 250, "missing coverage")
    subs = Counter(s.get("sub") for s in specs if s["intent"] == "unknown")
    check(len(subs) >= 12, f"unknown subcats {subs}")
    # 2. belirli saat/süre kuralları
    r = random.Random(0)
    seen_kinds = Counter()
    for _ in range(3000):
        te = time_expr(r, "set_alarm", {"british": 1})
        if te["slots"].get("ampm") is False and te["must"][0].startswith("half "):
            h = te["must"][0].split()[1]
            hh = int(h) if h.isdigit() else ONES.index(h)
            check(te["slots"]["time"] == f"{hh:02d}:30", f"half X {te}")
            seen_kinds["half_bare"] += 1
        te = time_expr(r, "set_alarm", {"military": 1})
        check("ampm" not in te["slots"] and (MIL.search(te["must"][0]) or H24.search(te["must"][0])), f"military {te}")
        if te["must"][0].startswith("oh six hundred"):
            check(te["slots"]["time"] == "06:00", "oh six hundred")
            seen_kinds["oh6"] += 1
        te = time_expr(r, "reminder", {"ctx": 1})
        if "tonight" in te["must"]:
            check(te["day"] == "today" and int(te["slots"]["time"][:2]) >= 18, f"tonight {te}")
            seen_kinds["tonight"] += 1
        te = time_expr(r, "set_alarm", {"ampm": 1})
        m = te["must"][0].lower()
        check(bool(re.search(r"p\.?m\.?$", m)) == (int(te["slots"]["time"][:2]) >= 12), f"ampm suffix {te}")
    check(seen_kinds["half_bare"] > 50 and seen_kinds["oh6"] > 5 and seen_kinds["tonight"] > 50, f"kinds {seen_kinds}")
    for ph, c, _ in FRACTIONS:
        check(validate({"intent": "set_timer", "slots": c})[0], f"fraction {ph}")
    # 3. prompt kurucu
    batch = specs[:6]
    u = gen_user_prompt(batch)
    check(u.count("target JSON:") == 6 and all(dumps(s["obj"]) in u for s in batch), "gen prompt items")
    check("exactly 6 strings" in u and all(m in u for s in batch for m in s["must"]), "gen prompt musts")
    ju = judge_user_prompt([("hello there", dumps(s["obj"])) for s in batch])
    check(ju.count("sentence: 'hello there'") == 6, "judge prompt")
    check(len(GEN_SYSTEM) < 7000 and len(JUDGE_SYSTEM) < 6000, "system prompt size")
    # 4. kural filtreleri
    A = lambda t, o, m=(): rule_checks(t, o, m)  # noqa: E731
    check(A("set an alarm for half seven", {"intent": "set_alarm", "slots": {"time": "07:30", "ampm": False}},
            ["half seven"]) is None, "half seven ok")
    check(A("alarm at oh six hundred", {"intent": "set_alarm", "slots": {"time": "06:00"}}, ["oh six hundred"]) is None,
          "military ok")
    check(A("alarm at 7", {"intent": "set_alarm", "slots": {"time": "07:00"}}) == "ampm_missing_flag", "ampm missing")
    check(A("alarm at 7 tonight", {"intent": "set_alarm", "slots": {"time": "07:00", "ampm": False}}) ==
          "ampm_flag_but_context", "ampm ctx")
    check(A("remind me to pay rent at 8 tonite", {"intent": "reminder", "slots": {"text": "pay rent", "time": "20:00"}})
          == "tonight_without_day", "tonite")
    check(A("remind me tmrw to pay rent", {"intent": "reminder", "slots": {"text": "pay rent", "day": "tomorrow"}}) is None,
          "tmrw canon")
    check(A("weather in kas this weekend", {"intent": "weather", "slots": {"location": "kas"}}) is None, "weekend")
    check(A("weather in izmir", {"intent": "weather", "slots": {"location": "ankara"}}) == "slot_value_not_in_text", "slot")
    check(A("timer 10 mins", {"intent": "set_timer", "slots": {"minutes": 10}}, ["10 minutes"]) == "phrase_missing", "must")
    check(A("i typed this in lowercase", {"intent": "unknown", "slots": {}}) == "style_instruction_leak", "leak style")
    # 5. gürültü artırımı: etiket ve korumalı değerler bozulmaz
    rr = random.Random(1)
    n_aug = 0
    samples = [("Could you turn the Living Room lights to warm white at 40%, please?",
                {"intent": "light", "slots": {"action": "set", "room": "living room", "brightness": 40, "color": "warm white"}}, []),
               ("Set a pasta timer for 1h 30m, thanks!", {"intent": "set_timer", "slots": {"hours": 1, "minutes": 30, "label": "pasta"}}, ["1h 30m"]),
               ("Remind me to call aunt fatma at half seven tonight.",
                {"intent": "reminder", "slots": {"text": "call aunt fatma", "time": "19:30", "day": "today"}}, ["half seven", "tonight"]),
               ("Please play Bohemian Rhapsody by Queen really loud", {"intent": "media", "slots": {"action": "play", "query": "bohemian rhapsody by queen"}}, []),
               ("What's the weather going to be like in Sanliurfa on Friday?", {"intent": "weather", "slots": {"location": "sanliurfa", "day": "friday"}}, ["on friday"])]
    for _ in range(300):
        for t, o, m in samples:
            for ops in (["voice"], ["filler"], ["typo"], ["voice", "typo"], ["filler", "typo"], None):
                out, info = augment(t, o, m, rr, ops)
                if out is None:
                    check(info in ("no_typo_slot", "unchanged") or info.startswith("aug_"), info)
                    check(not info.startswith("aug_slot") and info != "aug_phrase_missing", f"aug broke value: {info} {t}")
                    continue
                n_aug += 1
                check(rule_checks(out, o, m) is None, f"aug check {out}")
                if ops == ["voice"]:
                    check(out == out.lower() and "," not in out and "?" not in out, f"voice {out}")
                if ops == ["filler"]:
                    check(len(out.split()) > len(t.split()), "filler added")
                    check(not re.search(r"\d+\s+(uh|um|like|so|er|erm|hmm|well),?\s+(h|m|mins?|minutes?|hours?)\b", out.lower()),
                          f"filler split number/unit {out}")
    check(n_aug > 4000, f"aug produced {n_aug}")
    # 6. üretim hattı: sahte LLM, zaman aşımı enjeksiyonu, devam ettirme
    tmp = Path(tempfile.mkdtemp(prefix="genv4_"))
    ga = argparse.Namespace(n=60, seed=7, out_dir=str(tmp / "out"), batch=6, workers=3, limit=0, log_every=20)
    logs = []
    fake = FakeLLM(fail_calls={2, 5})
    a1 = run_gen(ga, fake, log=logs.append)
    check(a1["items"] == 60 and a1["err"] > 0, f"first run {a1}")
    raw = tmp / "out" / "raw_v4.jsonl"
    with open(raw, "a", encoding="utf-8") as f:
        f.write('{"spec_id": 3, "text": "half-writ')          # yarıda kesilmiş satır
    done1 = load_done(raw)
    a2 = run_gen(ga, FakeLLM(), log=logs.append)
    check(a2["items"] == 60 - len(done1) and a2["err"] == 0, f"resume {a2} done1 {len(done1)}")
    a3 = run_gen(ga, FakeLLM(), log=logs.append)
    check(a3["items"] == 0 and len(load_done(raw)) == 60, "nothing left")
    check(any("items/h" in x and "ETA" in x for x in logs), "progress log")
    ga2 = argparse.Namespace(**{**vars(ga), "n": 300, "limit": 0})
    run_gen(ga2, FakeLLM(), log=logs.append)
    # 7. finalize: v2 birleştirme, sızıntı filtresi (yalnızca sayılar), artırım, val ayrımı
    v2t, v2v = tmp / "v2_train.jsonl", tmp / "v2_val.jsonl"
    with open(v2t, "w", encoding="utf-8") as f:
        for t in ["turn off the kitchen lights", "set a timer for 5 minutes", "what time is it now"]:
            f.write(json.dumps({"text": t, "json": '{"intent":"unknown","slots":{}}', "intent": "unknown"}) + "\n")
    with open(v2v, "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": "hello", "json": '{"intent":"unknown","slots":{}}', "intent": "unknown"}) + "\n")
    rows = [r for r in _read_jsonl(raw) if "error" not in r and r.get("judge")]
    ref = tmp / "ref.jsonl"
    with open(ref, "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": rows[0]["text"].upper()}) + "\n")                      # birebir (normalize)
        long_rows = [r for r in rows[1:] if len(r["text"].split()) >= 8]
        w = long_rows[0]["text"].split()
        f.write(json.dumps({"text": " ".join(w + ["now"])}) + "\n")                        # yakın kopya
        f.write(json.dumps({"text": "what time is it now"}) + "\n")                        # v2'de var
    fa = argparse.Namespace(raw=[str(raw)], v2_train=str(v2t), v2_val=str(v2v), out_dir=str(tmp / "v4"),
                            stats=str(tmp / "stats.csv"), leak_ref=[str(ref)], leak_jaccard=0.8, val_new=20,
                            max_new_train=0, aug_frac=0.5, seed=0, clean_v2="off", unknown_max_frac=0.15,
                            raw_separate_ids=False)
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_finalize(fa)
    check(res["leak"]["new_leak_exact"] >= 1 and res["leak"]["new_leak_near"] >= 1, f"leak {res['leak']}")
    check(res["leak"]["v2_train_leak_exact"] == 1, f"v2 leak {res['leak']}")
    check(len(res["aug"]) > 0 and all(r["src"] == "v4_aug" for r in res["aug"]), "aug rows")
    vt = {norm(r["text"]) for r in res["val"]}
    check(not vt & {norm(r["text"]) for r in res["train"]}, "train/val overlap")
    val_src = {r["json"] + "|" + norm(r["text"]) for r in res["val"]}
    check(all(validate(json.loads(r["json"]))[0] for r in res["train"] + res["val"]), "final schema")
    check(Path(fa.stats).exists() and (tmp / "v4" / "train.jsonl").exists(), "outputs")
    del val_src
    print(f"selftest OK: {n_ok} checks; fake gen items {a1['items']}+{a2['items']}; "
          f"finalize train {len(res['train'])} val {len(res['val'])} aug {len(res['aug'])} "
          f"drops {dict(res['drops'])} leak {dict(res['leak'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="generate (resumable)")
    g.add_argument("--n", type=int, default=14000, help="total specs (ids 0..n-1)")
    g.add_argument("--seed", type=int, default=4040)
    g.add_argument("--out_dir", default="out_v4")
    g.add_argument("--url", default="http://localhost:11434")
    g.add_argument("--model", default="qwen3:14b")
    g.add_argument("--workers", type=int, default=4, help="concurrent requests (= OLLAMA_NUM_PARALLEL)")
    g.add_argument("--batch", type=int, default=6, help="items per LLM call")
    g.add_argument("--num_ctx", type=int, default=4096, help="must equal server OLLAMA_CONTEXT_LENGTH")
    g.add_argument("--timeout", type=int, default=300)
    g.add_argument("--retries", type=int, default=3)
    g.add_argument("--limit", type=int, default=0, help="process at most this many pending specs this run")
    g.add_argument("--log_every", type=int, default=60)
    f = sub.add_parser("finalize", help="(PC) filter + leak + augment + merge with v2")
    f.add_argument("--raw", nargs="+", default=["data/commands/v4/raw_v4.jsonl"])
    f.add_argument("--v2_train", default="data/commands/v2/train.jsonl")
    f.add_argument("--v2_val", default="data/commands/v2/val.jsonl")
    f.add_argument("--out_dir", default="data/commands/v4")
    f.add_argument("--stats", default="results/data_stats_v4.csv")
    f.add_argument("--leak_ref", nargs="*", default=[], help="held-out files (jsonl text / txt); only counts printed")
    f.add_argument("--leak_jaccard", type=float, default=0.8)
    f.add_argument("--val_new", type=int, default=600)
    f.add_argument("--max_new_train", type=int, default=0)
    f.add_argument("--aug_frac", type=float, default=0.3)
    f.add_argument("--unknown_max_frac", type=float, default=0.15)
    f.add_argument("--clean_v2", choices=["auto", "on", "off"], default="auto")
    f.add_argument("--raw_separate_ids", action="store_true", help="raw files come from different seeds")
    f.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("show", help="print sample prompts")
    s.add_argument("--k", type=int, default=6)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--seed", type=int, default=4040)
    p = sub.add_parser("promptstats", help="prompt sizes and spec distribution")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--seed", type=int, default=4040)
    sub.add_parser("selftest", help="unit tests with a fake LLM (no model calls)")
    a = ap.parse_args()
    {"gen": cmd_gen, "finalize": run_finalize, "show": cmd_show, "promptstats": cmd_promptstats,
     "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
