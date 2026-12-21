"""Built-in names for food, objects and scenes. The user can add, hide and remove names in the program.

Each entry is (name, hint). The name is what becomes the tag; the hint is an extra description, often in
English, that helps the model when a Korean name alone is ambiguous. Both are compared with the photo.
"""
from __future__ import annotations

FOOD = "food"
OBJECT = "object"
SCENE = "scene"
KINDS = {FOOD: "음식", OBJECT: "사물", SCENE: "풍경·장면"}

# how each kind of name is put into words for the model; the embeddings of all forms are averaged
TEMPLATES = {
    FOOD: ["{name}", "{name} 사진", "음식 사진: {name}"],
    OBJECT: ["{name}", "{name} 사진"],
    SCENE: ["{name}", "{name} 사진"],
}
HINT_TEMPLATES = {
    FOOD: ["a photo of {hint}, a type of food"],
    OBJECT: ["a photo of {hint}"],
    SCENE: ["a photo of {hint}"],
}

BUILTIN: dict[str, list[tuple[str, str]]] = {
    FOOD: [
        # 밥·죽
        ("비빔밥", "bibimbap, rice with mixed vegetables"), ("돌솥비빔밥", "dolsot bibimbap in a hot stone bowl"),
        ("김밥", "gimbap, Korean seaweed rice rolls"), ("볶음밥", "fried rice"), ("김치볶음밥", "kimchi fried rice"),
        ("오므라이스", "omurice, omelette over rice"), ("카레라이스", "curry rice"), ("덮밥", "rice bowl with toppings"),
        ("주먹밥", "rice ball"), ("죽", "Korean rice porridge"), ("초밥", "sushi"), ("회덮밥", "raw fish rice bowl"),
        # 국·찌개·탕
        ("김치찌개", "kimchi stew"), ("된장찌개", "soybean paste stew"), ("순두부찌개", "soft tofu stew"),
        ("부대찌개", "budae jjigae, army stew with sausage and ramen"), ("청국장", "cheonggukjang fermented soybean stew"),
        ("미역국", "seaweed soup"), ("갈비탕", "galbitang, short rib soup"), ("설렁탕", "seolleongtang, milky ox bone soup"),
        ("곰탕", "gomtang, beef bone soup"), ("삼계탕", "samgyetang, ginseng chicken soup"),
        ("감자탕", "gamjatang, pork bone and potato stew"), ("육개장", "yukgaejang, spicy beef soup"),
        ("해장국", "haejangguk, hangover soup"), ("순대국", "sundae gukbap, blood sausage soup with rice"),
        ("떡국", "tteokguk, rice cake soup"), ("만둣국", "dumpling soup"), ("매운탕", "spicy fish stew"),
        ("추어탕", "loach soup"), ("동태찌개", "pollock stew"), ("콩나물국", "bean sprout soup"),
        # 고기·구이
        ("삼겹살", "samgyeopsal, grilled pork belly"), ("목살구이", "grilled pork neck"), ("불고기", "bulgogi, marinated beef"),
        ("소갈비", "grilled beef short ribs"), ("돼지갈비", "grilled pork ribs"), ("LA갈비", "LA galbi, flanken cut beef ribs"),
        ("제육볶음", "spicy stir-fried pork"), ("닭갈비", "dakgalbi, spicy stir-fried chicken"),
        ("보쌈", "bossam, boiled pork slices with kimchi"), ("족발", "jokbal, braised pig trotters"),
        ("곱창", "grilled beef intestines"), ("막창", "grilled pork intestines"), ("찜닭", "jjimdak, braised chicken"),
        ("수육", "boiled pork slices"), ("스테이크", "steak"), ("양꼬치", "lamb skewers"), ("훠궈", "hot pot"),
        ("샤브샤브", "shabu-shabu"),
        # 치킨·분식
        ("치킨", "Korean fried chicken"), ("양념치킨", "seasoned spicy fried chicken"),
        ("떡볶이", "tteokbokki, spicy rice cakes"), ("라볶이", "rabokki, tteokbokki with ramen"),
        ("순대", "sundae, Korean blood sausage"), ("튀김", "fried snacks, tempura"), ("어묵", "fish cake skewers"),
        ("만두", "dumplings"), ("라면", "ramen noodles"), ("쫄면", "jjolmyeon, spicy chewy noodles"),
        ("핫도그", "corn dog"), ("붕어빵", "bungeoppang, fish-shaped pastry"), ("호떡", "hotteok, sweet pancake"),
        # 면
        ("냉면", "naengmyeon, cold buckwheat noodles"), ("비빔냉면", "spicy cold noodles"), ("물냉면", "cold noodle soup"),
        ("칼국수", "kalguksu, knife-cut noodle soup"), ("잔치국수", "janchi guksu, warm noodle soup"),
        ("짜장면", "jjajangmyeon, black bean noodles"), ("짬뽕", "jjamppong, spicy seafood noodle soup"),
        ("우동", "udon"), ("소바", "soba"), ("쌀국수", "pho, Vietnamese noodle soup"), ("파스타", "pasta"),
        ("콩국수", "cold soybean noodle soup"), ("막국수", "makguksu, buckwheat noodles"),
        # 중식·일식·양식
        ("탕수육", "tangsuyuk, sweet and sour pork"), ("마라탕", "malatang, spicy hot pot soup"),
        ("돈가스", "tonkatsu, breaded pork cutlet"), ("라멘", "Japanese ramen"), ("회", "sliced raw fish, sashimi"),
        ("피자", "pizza"), ("햄버거", "hamburger"), ("샌드위치", "sandwich"), ("샐러드", "salad"),
        ("타코", "tacos"), ("반미", "banh mi sandwich"), ("카레", "curry"), ("딤섬", "dim sum"),
        # 반찬·전
        ("김치", "kimchi"), ("파전", "pajeon, green onion pancake"), ("해물파전", "seafood pancake"),
        ("김치전", "kimchi pancake"), ("빈대떡", "mung bean pancake"), ("잡채", "japchae, glass noodles"),
        ("계란말이", "rolled omelette"), ("계란찜", "steamed egg"), ("갈비찜", "galbijjim, braised short ribs"),
        ("아귀찜", "braised spicy monkfish"), ("생선구이", "grilled fish"), ("고등어구이", "grilled mackerel"),
        ("간장게장", "soy sauce marinated raw crab"), ("양념게장", "spicy marinated raw crab"),
        ("떡", "Korean rice cakes"), ("한정식", "Korean table d'hote with many side dishes"),
        ("도시락", "lunch box"),
        # 해산물
        ("조개구이", "grilled clams"), ("대게", "snow crab"), ("랍스터", "lobster"), ("새우", "shrimp"),
        ("굴", "oysters"), ("전복", "abalone"), ("낙지볶음", "stir-fried octopus"), ("산낙지", "live octopus"),
        # 디저트·음료
        ("케이크", "cake"), ("생일 케이크", "birthday cake with candles"), ("빵", "bread"), ("크루아상", "croissant"),
        ("도넛", "donut"), ("마카롱", "macarons"), ("쿠키", "cookies"), ("와플", "waffle"), ("팬케이크", "pancakes"),
        ("빙수", "bingsu, shaved ice dessert"), ("아이스크림", "ice cream"), ("과일", "fruit"),
        ("수박", "watermelon"), ("딸기", "strawberries"), ("커피", "coffee"), ("라테", "latte with latte art"),
        ("차", "a cup of tea"), ("버블티", "bubble tea"), ("맥주", "beer"), ("소주", "soju"), ("와인", "wine"),
        ("칵테일", "cocktail"), ("막걸리", "makgeolli, rice wine"),
    ],
    OBJECT: [
        ("강아지", "a dog"), ("고양이", "a cat"), ("새", "a bird"), ("물고기", "fish in water"),
        ("꽃", "flowers"), ("나무", "a tree"), ("자동차", "a car"), ("자전거", "a bicycle"), ("비행기", "an airplane"),
        ("기차", "a train"), ("배", "a boat or ship"), ("책", "books"), ("컴퓨터", "a computer"), ("휴대폰", "a smartphone"),
        ("장난감", "toys"), ("인형", "a stuffed toy"), ("공", "a ball"), ("우산", "an umbrella"), ("가방", "a bag"),
        ("신발", "shoes"), ("옷", "clothes"), ("선물", "a gift box"),
        ("문서", "a document or paper with text"), ("영수증", "a receipt"), ("화면 캡처", "a screenshot of a phone or computer"),
        ("그림", "a drawing or painting"), ("악기", "a musical instrument"), ("텐트", "a tent"),
        ("크리스마스 트리", "a Christmas tree"),
    ],
    SCENE: [
        ("바다", "the sea and beach"), ("해변", "a sandy beach"), ("산", "mountains"), ("숲", "a forest"),
        ("호수", "a lake"), ("강", "a river"), ("계곡", "a valley stream"), ("폭포", "a waterfall"),
        ("눈 풍경", "snow"), ("일출", "sunrise"), ("노을", "sunset"), ("야경", "a city at night"), ("밤하늘", "the night sky"),
        ("도시", "a city street"), ("공원", "a park"), ("놀이공원", "an amusement park"), ("캠핑", "camping"),
        ("수영장", "a swimming pool"), ("카페", "inside a cafe"), ("식당", "inside a restaurant"),
        ("공항", "an airport"), ("박물관", "a museum"), ("성당·교회", "a church"), ("절", "a Buddhist temple"),
        ("궁궐", "a Korean palace"), ("벚꽃", "cherry blossoms"), ("단풍", "autumn leaves"),
        ("생일 파티", "a birthday party"), ("결혼식", "a wedding"), ("졸업식", "a graduation ceremony"),
        ("운동회", "a sports day"), ("단체 사진", "a group photo of many people"), ("셀카", "a selfie"),
        ("아기", "a baby"),
    ],
}


def prompts(name: str, kind: str, hint: str = "") -> list[str]:
    out = [t.format(name=name) for t in TEMPLATES.get(kind, ["{name}"])]
    if hint:
        out += [t.format(hint=hint) for t in HINT_TEMPLATES.get(kind, ["{hint}"])]
    return out
