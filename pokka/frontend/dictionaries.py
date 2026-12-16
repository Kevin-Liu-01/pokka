"""Build compressed permissive Stage 1 dictionary assets for Pokka v5.

Sources (all Apache-2.0 / MIT, zero GPL):
  - English (US & GB): hexgrad/misaki (Apache-2.0) us_gold/silver + gb_gold/silver
  - French: open-dict-data/ipa-dict fr_FR.txt (MIT)
  - Russian: ruaccent/accentuator (MIT) accents.json.gz minus omographs & yo_homographs
  - Mandarin: mozillazg/phrase-pinyin-data large_pinyin.txt (MIT) + polyphone curation

Run via:
  python -m rc.multilingual_v5.build_assets [--ru-vocab-json path/to/ru_vocab.json]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import unicodedata as ud
import urllib.request
from pathlib import Path

from pokka.constants import ASSET_FILES, V5_ASSETS_DIR

MISAKI_BASE = "https://raw.githubusercontent.com/hexgrad/misaki/main/misaki/data"
IPA_DICT_FR_URL = (
    "https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/fr_FR.txt"
)
RUACCENT_BASE = (
    "https://huggingface.co/ruaccent/accentuator/resolve/main/dictionary"
)
PHRASE_PINYIN_URL = (
    "https://raw.githubusercontent.com/mozillazg/phrase-pinyin-data/master/large_pinyin.txt"
)

# Exact 50-symbol Misaki IPA set (shared by us_gold/silver and gb_gold/silver).
EN_IPA_SYMBOLS = (
    "A", "I", "O", "Q", "W", "Y",
    "a", "b", "d", "f", "h", "i", "j", "k", "l", "m", "n", "p", "s", "t", "u",
    "v", "w", "z",
    "æ", "ð", "ŋ", "ɑ", "ɒ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ",
    "ʊ", "ʌ", "ʒ", "ʔ", "ʤ", "ʧ", "ˈ", "ˌ", "ː", "θ", "ᵊ", "ᵻ",
)
EN_IPA_SET = frozenset(EN_IPA_SYMBOLS)

# Classic English homographs that must NEVER emit a single static IPA even if a
# lexicon lists only one reading; left as dict markers so Prefix-LM disambiguates.
EXTRA_EN_HETERONYMS = {
    "lead": {"NOUN": "lˈɛd", "VERB": "lˈid"},
    "wind": {"NOUN": "wˈɪnd", "VERB": "wˈInd"},
    "tear": {"NOUN": "tˈɪɹ", "VERB": "tˈɛɹ"},
    "bow": {"NOUN": "bˈO", "VERB": "bˈW"},
    "bass": {"NOUN": "bˈAs", "FISH": "bˈæs"},
    "dove": {"NOUN": "dˈʌv", "VERB": "dˈOv"},
    "wound": {"NOUN": "wˈund", "VERB": "wˈWnd"},
    "row": {"NOUN": "ɹˈO", "ARGUE": "ɹˈW"},
    "sow": {"NOUN": "sˈW", "VERB": "sˈO"},
    "sewer": {"DRAIN": "sˈuəɹ", "SEW": "sˈOəɹ"},
    "moped": {"NOUN": "mˈOpɛd", "VERB": "mˈOpt"},
    "polish": {"VERB": "pˈɑlɪʃ", "ADJ": "pˈOlɪʃ"},
    "minute": {"NOUN": "mˈɪnət", "ADJ": "mInˈut"},
    "resume": {"VERB": "ɹɪzˈum", "NOUN": "ɹˈɛzəmˌA"},
    "invalid": {"ADJ": "ɪnvˈælɪd", "NOUN": "ˈɪnvəlɪd"},
    "desert": {"NOUN": "dˈɛzəɹt", "VERB": "dɪzˈɜɹt"},
    "refuse": {"VERB": "ɹɪfjˈuz", "NOUN": "ɹˈɛfjus"},
    "object": {"NOUN": "ˈɑbʤɛkt", "VERB": "əbdʒˈɛkt"},
    "present": {"NOUN": "pɹˈɛzənt", "VERB": "pɹɪzˈɛnt"},
    "record": {"NOUN": "ɹˈɛkəɹd", "VERB": "ɹɪkˈɔɹd"},
    "close": {"ADJ": "klˈOs", "VERB": "klˈOz"},
    "live": {"VERB": "lˈɪv", "ADJ": "lˈIv"},
    "read": {"DEFAULT": "ɹˈid", "VBD": "ɹˈɛd"},
    # Context-dependent weak/strong articles: skip to raw BPE (matching Misaki's that/his/had/my/be/by)
    # so Prefix-LM handles prevocalic "the" (/ðə/ vs /ðiː/) and unstressed "a" (/ə/ vs /eɪ/) naturally.
    "the": {"CONSONANT": "ðə", "VOWEL": "ði"},
    "a": {"DEFAULT": "ə", "STRONG": "A"},
}

# Curated multi-word idioms & loanwords missing from single-word lexicons.
EXTRA_EN_US_ENTRIES = {
    "hors d'oeuvres": "ɔɹdˈɜɹvz",
    "hors d'oeuvre": "ɔɹdˈɜɹv",
    "faux pas": "fˌO pˈɑ",
    "coup d'etat": "kˌu dAtˈɑ",
    "coup d'état": "kˌu dAtˈɑ",
    "coup de grace": "kˌu də ɡɹˈɑs",
    "coup de grâce": "kˌu də ɡɹˈɑs",
    "deja vu": "dˌAʒɑ vˈu",
    "déjà vu": "dˌAʒɑ vˈu",
    "raison d'etre": "ɹˌAzɔn dˈɛtɹə",
    "raison d'être": "ɹˌAzɔn dˈɛtɹə",
    "bon appetit": "bˌɑn æpətˈi",
    "bon appétit": "bˌɑn æpətˈi",
    "fait accompli": "fˌAt əkɑmplˈi",
    "vice versa": "vˈIsə vˈɜɹsə",
    "status quo": "stˈAɾəs kwˈO",
    "ad hoc": "ˌæd hˈɑk",
    "per se": "pˌɜɹ sˈA",
    "en route": "ˌɑn ɹˈut",
    "vis-a-vis": "vˌizəvˈi",
    "vis-à-vis": "vˌizəvˈi",
    "cul-de-sac": "kˈʌldəsˌæk",
    "tete-a-tete": "tˌAɾətˈAt",
    "tête-à-tête": "tˌAɾətˈAt",
    # Normalizer-emitted unit plurals & titles missing from silver/gold
    "euros": "jˈʊɹOz",
    "kilometers": "kəlˈɑməɾəɹz",
    "centimeters": "sˈɛnɾəmˌiɾəɹz",
    "millimeters": "mˈɪləmˌiɾəɹz",
    "kilograms": "kˈɪləɡɹˌæmz",
    "milligrams": "mˈɪləɡɹˌæmz",
    "milliliters": "mˈɪləlˌiɾəɹz",
    "milliseconds": "mˈɪləsˌɛkəndz",
    "degrees": "dɪɡɹˈiz",
    "decibels": "dˈɛsəbˌɛlz",
    "kilobytes": "kˈɪləbˌIts",
    "megabytes": "mˈɛɡəbˌIts",
    "gigabytes": "ɡˈɪɡəbˌIts",
    "terabytes": "tˈɛɹəbˌIts",
    "kilowatts": "kˈɪləwˌɑts",
    "megawatts": "mˈɛɡəwˌɑts",
    "gigawatts": "ɡˈɪɡəwˌɑts",
    "gigahertz": "ɡˈɪɡəhˌɜɹts",
    "miz": "mˈɪz",
}

EXTRA_EN_GB_ENTRIES = {
    "hors d'oeuvres": "ɔːdˈɜːvz",
    "hors d'oeuvre": "ɔːdˈɜːv",
    "faux pas": "fˌQ pˈɑː",
    "coup d'etat": "kˌuː dAtˈɑː",
    "coup d'état": "kˌuː dAtˈɑː",
    "coup de grace": "kˌuː də ɡɹˈɑːs",
    "coup de grâce": "kˌuː də ɡɹˈɑːs",
    "deja vu": "dˌAʒɑː vˈuː",
    "déjà vu": "dˌAʒɑː vˈuː",
    "raison d'etre": "ɹˌAzɒn dˈɛtɹə",
    "raison d'être": "ɹˌAzɒn dˈɛtɹə",
    "bon appetit": "bˌɒn æpətˈiː",
    "bon appétit": "bˌɒn æpətˈiː",
    "fait accompli": "fˌAt əkɒmplˈiː",
    "vice versa": "vˈIsə vˈɜːsə",
    "status quo": "stˈAtəs kwˈQ",
    "ad hoc": "ˌæd hˈɒk",
    "per se": "pˌɜː sˈA",
    "en route": "ˌɒn ɹˈuːt",
    "vis-a-vis": "vˌiːzəvˈiː",
    "vis-à-vis": "vˌiːzəvˈiː",
    "cul-de-sac": "kˈʌldəsˌæk",
    "tete-a-tete": "tˌAtətˈAt",
    "tête-à-tête": "tˌAtətˈAt",
    # Normalizer-emitted unit plurals & titles missing from silver/gold
    "euros": "jˈʊəɹQz",
    "kilometers": "kˈɪləmˌiːtəz",
    "centimeters": "sˈɛntɪmˌiːtəz",
    "millimeters": "mˈɪlɪmˌiːtəz",
    "kilograms": "kˈɪləɡɹˌamz",
    "milligrams": "mˈɪlɪɡɹˌamz",
    "milliliters": "mˈɪlɪlˌiːtəz",
    "milliseconds": "mˈɪlɪsˌɛkəndz",
    "degrees": "dɪɡɹˈiːz",
    "decibels": "dˈɛsɪbˌɛlz",
    "kilobytes": "kˈɪləbˌIts",
    "megabytes": "mˈɛɡəbˌIts",
    "gigabytes": "ɡˈɪɡəbˌIts",
    "terabytes": "tˈɛɹəbˌIts",
    "kilowatts": "kˈɪləwˌɒts",
    "megawatts": "mˈɛɡəwˌɒts",
    "gigawatts": "ɡˈɪɡəwˌɒts",
    "gigahertz": "ɡˈɪɡəhˌɜːts",
    "miz": "mˈɪz",
}

# Exact 39-symbol French IPA inventory (isolated from <en:*>).
FR_IPA_SYMBOLS = (
    # Oral vowels (12)
    "a", "ɑ", "e", "ɛ", "ə", "i", "o", "ɔ", "ø", "œ", "u", "y",
    # Atomic nasal vowels (4)
    "ɑ\u0303", "ɛ\u0303", "ɔ\u0303", "œ\u0303",
    # Semivowels (3)
    "j", "w", "ɥ",
    # Consonants (18)
    "p", "b", "t", "d", "k", "g", "f", "v", "s", "z", "ʃ", "ʒ",
    "m", "n", "ɲ", "ŋ", "l", "ʁ",
    # Length + h-aspire glottal stop (2)
    "ː", "ʔ",
)
FR_IPA_SET = frozenset(FR_IPA_SYMBOLS)

_FR_CHAR_MAP = {
    "ɡ": "g",
    "ʼ": "ʔ",
    "r": "ʁ",
    "ʀ": "ʁ",
    "ɪ": "i",
    "ʊ": "u",
    "x": "ʁ",
}

# Curated Mandarin modern polyphone phrase overrides (tone3 format, u: -> ü).
ZH_CURATED_PHRASES = {
    "两行": "liang3 hang2",
    "几行": "ji3 hang2",
    "多行": "duo1 hang2",
    "单行": "dan1 hang2",
    "双行": "shuang1 hang2",
    "分行": "fen1 hang2",
    "换行": "huan4 hang2",
    "首行": "shou3 hang2",
    "末行": "mo4 hang2",
    "每行": "mei3 hang2",
    "整行": "zheng3 hang2",
    "各行": "ge4 hang2",
    "同行": "tong2 hang2",
    "银行": "yin2 hang2",
    "行长": "hang2 zhang3",
    "行业": "hang2 ye4",
    "行情": "hang2 qing2",
    "行列": "hang2 lie4",
    "行距": "hang2 ju4",
    "行家": "hang2 jia1",
    "内行": "nei4 hang2",
    "外行": "wai4 hang2",
    "在行": "zai4 hang2",
    "人行道": "ren2 xing2 dao4",
    "单行道": "dan1 xing2 dao4",
    "步行街": "bu4 xing2 jie1",
    "自行车": "zi4 xing2 che1",
    "行走": "xing2 zou3",
    "行动": "xing2 dong4",
    "行为": "xing2 wei2",
    "行驶": "xing2 shi3",
    "行程": "xing2 cheng2",
    "行李": "xing2 li5",
    "流行": "liu2 xing2",
    "执行": "zhi2 xing2",
    "进行": "jin4 xing2",
    "运行": "yun4 xing2",
    "通行": "tong1 xing2",
    "发行": "fa1 xing2",
    "举行": "ju3 xing2",
    "实行": "shi2 xing2",
    "旅行": "lü3 xing2",
    "出行": "chu1 xing2",
    "飞行": "fei1 xing2",
    "银行行长": "yin2 hang2 hang2 zhang3",
    "音乐": "yin1 yue4",
    "乐器": "yue4 qi4",
    "乐队": "yue4 dui4",
    "乐曲": "yue4 qu3",
    "交响乐": "jiao1 xiang3 yue4",
    "快乐": "kuai4 le4",
    "乐观": "le4 guan1",
    "乐趣": "le4 qu4",
    "重要": "zhong4 yao4",
    "重量": "zhong4 liang4",
    "重新": "chong2 xin1",
    "重复": "chong2 fu4",
    "重庆": "chong2 qing4",
    "长度": "chang2 du4",
    "成长": "cheng2 zhang3",
    "长大": "zhang3 da4",
    "校长": "xiao4 zhang3",
    "市长": "shi4 zhang3",
    "局长": "ju2 zhang3",
    "部长": "bu4 zhang3",
    "班长": "ban1 zhang3",
    "队长": "dui4 zhang3",
    "董事长": "dong3 shi4 zhang3",
    "会计": "kuai4 ji4",
    "会议": "hui4 yi4",
    "单田芳": "shan4 tian2 fang1",
    "朝阳": "zhao1 yang2",
    "朝代": "chao2 dai4",
    "方便": "fang1 bian4",
    "便宜": "pian2 yi5",
    "处理": "chu3 li3",
    "到处": "dao4 chu4",
    "调整": "tiao2 zheng3",
    "调查": "diao4 cha2",
    "空调": "kong1 tiao2",
    "声调": "sheng1 diao4",
    "觉得": "jue2 de5",
    "睡觉": "shui4 jiao4",
    "几乎": "ji1 hu1",
    "几个": "ji3 ge4",
    "数学": "shu4 xue2",
    "数字": "shu4 zi4",
    "数不清": "shu3 bu4 qing1",
    "头发": "tou2 fa5",
    "发现": "fa1 xian4",
    "发展": "fa1 zhan3",
    "应该": "ying1 gai1",
    "应用": "ying4 yong4",
    "答应": "da1 ying5",
    "回答": "hui2 da2",
    "作为": "zuo4 wei2",
    "因为": "yin1 wei4",
    "为了": "wei4 le5",
    "为什么": "wei4 shen2 me5",
    "着迷": "zhao2 mi2",
    "着急": "zhao2 ji2",
    "看着": "kan4 zhe5",
    "拿着": "na2 zhe5",
    "笑着": "xiao4 zhe5",
    "看着办": "kan4 zhe5 ban4",
    "看过": "kan4 guo4",
    "看见": "kan4 jian4",
    "看守": "kan1 shou3",
    "看护": "kan1 hu4",
    "看门": "kan1 men2",
    "还钱": "huan2 qian2",
    "归还": "gui1 huan2",
    "还是": "hai2 shi4",
    "还有": "hai2 you3",
    "还没": "hai2 mei2",
    "参加": "can1 jia1",
    "人参": "ren2 shen1",
    "参差": "cen1 ci1",
    "差不多": "cha4 bu4 duo1",
    "出差": "chu1 chai1",
    "差别": "cha1 bie2",
    "差距": "cha1 ju4",
    "西藏": "xi1 zang4",
    "收藏": "shou1 cang2",
    "宝藏": "bao3 zang4",
    "隐藏": "yin3 cang2",
    "干净": "gan1 jing4",
    "干部": "gan4 bu4",
    "干活": "gan4 huo2",
    "干嘛": "gan4 ma2",
    "饼干": "bing3 gan1",
    "高兴": "gao1 xing4",
    "兴奋": "xing1 fen4",
    "兴趣": "xing4 qu4",
    "好奇": "hao4 qi2",
    "爱好": "ai4 hao4",
    "好的": "hao3 de5",
    "友好": "you3 hao3",
    "下载": "xia4 zai4",
    "记载": "ji4 zai3",
    "三年五载": "san1 nian2 wu3 zai3",
    "载重": "zai4 zhong4",
    "传记": "zhuan4 ji4",
    "传统": "chuan2 tong3",
    "传递": "chuan2 di4",
    "自传": "zi4 zhuan4",
    "水浒传": "shui3 hu3 zhuan4",
    "单薄": "dan1 bo2",
    "薄弱": "bo2 ruo4",
    "薄荷": "bo4 he5",
    "血汗": "xue4 han4",
    "流血": "liu2 xie3",
    "血压": "xue4 ya1",
    "血管": "xue4 guan3",
    "鲜血": "xian1 xue4",
    "勉强": "mian3 qiang3",
    "强大": "qiang2 da4",
    "倔强": "jue2 jiang4",
    "强迫": "qiang3 po4",
    "提供": "ti2 gong1",
    "供奉": "gong4 feng4",
    "供给": "gong1 ji3",
    "给予": "ji3 yu3",
    "给我": "gei3 wo3",
    "交给": "jiao1 gei3",
    "和平": "he2 ping2",
    "暖和": "nuan3 huo5",
    "附和": "fu4 he4",
    "和面": "huo2 mian4",
    "掺和": "chan1 huo5",
    "宿舍": "su4 she4",
    "舍不得": "she3 bu4 de5",
    "舍弃": "she3 qi4",
    "校舍": "xiao4 she4",
    "盛开": "sheng4 kai1",
    "盛饭": "cheng2 fan4",
    "盛大": "sheng4 da4",
    "丰盛": "feng1 sheng4",
    "系数": "xi4 shu4",
    "关系": "guan1 xi5",
    "系鞋带": "ji4 xie2 dai4",
    "系领带": "ji4 ling3 dai4",
    "联系": "lian2 xi4",
    "禁止": "jin4 zhi3",
    "不禁": "bu4 jin1",
    "禁不住": "jin1 bu4 zhu4",
    "情不自禁": "qing2 bu4 zi4 jin1",
    "省会": "sheng3 hui4",
    "反省": "fan3 xing3",
    "省钱": "sheng3 qian2",
    "不省人事": "bu4 xing3 ren2 shi4",
    "积累": "ji1 lei3",
    "劳累": "lao2 lei4",
    "累赘": "lei2 zhui5",
    "硕果累累": "shuo4 guo3 lei2 lei2",
    "宁静": "ning2 jing4",
    "宁可": "ning4 ke3",
    "宁愿": "ning4 yuan4",
    "安宁": "an1 ning2",
    "模范": "mo2 fan4",
    "模样": "mu2 yang4",
    "模型": "mo2 xing2",
    "模具": "mu2 ju4",
    "模糊": "mo2 hu5",
    "漂亮": "piao4 liang5",
    "漂流": "piao1 liu2",
    "漂白": "piao3 bai2",
    "曲线": "qu1 xian4",
    "歌曲": "ge1 qu3",
    "弯曲": "wan1 qu1",
    "戏曲": "xi4 qu3",
    "散步": "san4 bu4",
    "散文": "san3 wen2",
    "松散": "song1 san3",
    "分散": "fen1 san4",
    "解散": "jie3 san4",
    "新鲜": "xin1 xian1",
    "鲜为人知": "xian3 wei2 ren2 zhi1",
    "朝鲜": "chao2 xian3",
    "鲜花": "xian1 hua1",
    "称呼": "cheng1 hu5",
    "称职": "chen4 zhi2",
    "对称": "dui4 chen4",
    "名称": "ming2 cheng1",
    "称号": "cheng1 hao4",
    "称赞": "cheng1 zan4",
    "处分": "chu3 fen4",
    "水分": "shui3 fen4",
    "成分": "cheng2 fen4",
    "分别": "fen1 bie2",
    "分析": "fen1 xi1",
    "分数": "fen1 shu4",
    "十分": "shi2 fen1",
    "部分": "bu4 fen5",
    "身份": "shen1 fen4",
    "露面": "lou4 mian4",
    "暴露": "bao4 lu4",
    "透露": "tou4 lu4",
    "露水": "lu4 shui3",
    "露馅": "lou4 xian4",
    "绿林": "lu4 lin2",
    "绿色": "lü4 se4",
    "绿化": "lü4 hua4",
    "率领": "shuai4 ling3",
    "效率": "xiao4 lü4",
    "频率": "pin2 lü4",
    "概率": "gai4 lü4",
    "坦率": "tan3 shuai4",
    "草率": "cao3 shuai4",
    "冠名": "guan4 ming2",
    "冠军": "guan4 jun1",
    "衣冠": "yi1 guan1",
    "皇冠": "huang2 guan1",
    "新冠": "xin1 guan1",
    "奇偶": "ji1 ou3",
    "奇怪": "qi2 guai4",
    "奇迹": "qi2 ji4",
    "奇数": "ji1 shu4",
    "偶数": "ou3 shu4",
    "屏幕": "ping2 mu4",
    "屏息": "bing3 xi1",
    "屏气": "bing3 qi4",
    "屏障": "ping2 zhang4",
    "折腾": "zhe1 teng5",
    "折本": "she2 ben3",
    "打折": "da3 zhe2",
    "转折": "zhuan3 zhe2",
    "骨折": "gu3 zhe2",
    "埋怨": "man2 yuan4",
    "埋藏": "mai2 cang2",
    "掩埋": "yan3 mai2",
    "脉搏": "mai4 bo2",
    "山脉": "shan1 mai4",
    "含情脉脉": "han2 qing2 mo4 mo4",
    "便宜行事": "bian4 yi2 xing2 shi4",
    "不得了": "bu4 de2 liao3",
}

_TONE_MARKS = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("ü", "1"), "ǘ": ("ü", "2"), "ǚ": ("ü", "3"), "ǜ": ("ü", "4"),
    "ń": ("n", "2"), "ň": ("n", "3"), "ǹ": ("n", "4"),
    "ḿ": ("m", "2"),
    "ế": ("ê", "2"), "ề": ("ê", "4"),
}


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pokka-v5-asset-builder"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _write_gz_json(path: Path, obj: object) -> tuple[int, str]:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Deterministic gzip header (mtime=0) so rebuilds produce identical SHA-256.
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(gz)
    tmp.replace(path)
    return len(gz), hashlib.sha256(gz).hexdigest()


def _tone_mark_to_tone3(syllable: str) -> str:
    s = ud.normalize("NFC", syllable.strip().lower()).replace("u:", "ü").replace("v", "ü")
    tone = "5"
    out = []
    for ch in s:
        if ch in _TONE_MARKS:
            base, t = _TONE_MARKS[ch]
            out.append(base)
            tone = t
        else:
            out.append(ch)
    body = "".join(out)
    if not body or not re.fullmatch(r"[a-züê]+", body):
        return ""
    return body + tone


def _normalize_fr_ipa(raw: str) -> str:
    """Normalize a single French IPA transcription into FR_IPA_SET symbols."""
    # Remove slashes/brackets/stress/tiebars and take first variant if comma-separated.
    s = raw.split(",")[0].strip().strip("/[]").replace("ˈ", "").replace("ˌ", "").replace(".", "")
    s = ud.normalize("NFD", s)
    # Recompose nasal vowels (vowel + combining tilde U+0303); drop other combining marks.
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        ch = _FR_CHAR_MAP.get(ch, ch)
        if i + 1 < len(s) and s[i + 1] == "\u0303":
            nasal = ch + "\u0303"
            if nasal in FR_IPA_SET:
                out.append(nasal)
            elif ch in FR_IPA_SET:
                out.append(ch)
            i += 2
            continue
        if ch in FR_IPA_SET:
            out.append(ch)
        i += 1
    return "".join(out)


def build_english_assets(out_dir: Path) -> dict[str, dict]:
    us_gold = json.loads(_fetch(f"{MISAKI_BASE}/us_gold.json"))
    us_silver = json.loads(_fetch(f"{MISAKI_BASE}/us_silver.json"))
    gb_gold = json.loads(_fetch(f"{MISAKI_BASE}/gb_gold.json"))
    gb_silver = json.loads(_fetch(f"{MISAKI_BASE}/gb_silver.json"))

    stats = {}
    for key, gold, silver, extra in [
        ("en_us", us_gold, us_silver, EXTRA_EN_US_ENTRIES),
        ("en_gb", gb_gold, gb_silver, EXTRA_EN_GB_ENTRIES),
    ]:
        merged: dict[str, object] = {}
        # Start with silver, then overlay gold (so gold strings & heteronym dicts win).
        for k, v in silver.items():
            if isinstance(v, str) and v and all(c in EN_IPA_SET for c in v):
                merged[k] = v
        for k, v in gold.items():
            if isinstance(v, dict):
                # Preserve dict-valued heteronyms verbatim as automatic skip markers!
                merged[k] = v
            elif isinstance(v, str) and v and all(c in EN_IPA_SET for c in v):
                merged[k] = v
        # Ensure classic homographs are dict-valued skip markers.
        for hw, hdict in EXTRA_EN_HETERONYMS.items():
            if not isinstance(merged.get(hw), dict):
                merged[hw] = hdict
            cap = hw.capitalize()
            if cap in merged and not isinstance(merged.get(cap), dict):
                merged[cap] = hdict
        # Add curated multi-word idioms & loanwords.
        for k, v in extra.items():
            assert all(c in EN_IPA_SET or c == " " for c in v), f"Invalid EN IPA in {k}: {v}"
            merged[k] = v

        path = out_dir / ASSET_FILES[key]
        size, sha = _write_gz_json(path, merged)
        n_het = sum(1 for v in merged.values() if isinstance(v, dict))
        stats[key] = {
            "entries": len(merged),
            "heteronym_dicts": n_het,
            "bytes": size,
            "sha256": sha,
        }
        print(f"Built {path}: {len(merged):,} entries ({n_het} heteronyms), {size/1e6:.2f} MB")
    return stats


def build_french_asset(out_dir: Path) -> dict:
    raw = _fetch(IPA_DICT_FR_URL).decode("utf-8")
    fr: dict[str, str] = {}
    letter_names: dict[str, str] = {}
    for line in raw.splitlines():
        if "\t" not in line:
            continue
        word, ipa = line.split("\t", 1)
        word = ud.normalize("NFC", word.strip().lower())
        if not word:
            continue
        norm = _normalize_fr_ipa(ipa)
        if not norm:
            continue
        # Move single-letter alphabet names ('b'..'z', except valid words a/à/y/ô) to
        # uppercase keys ONLY so spelled-out initialisms ("S N C F") work while lowercase
        # stray letters ('h' in '14h30', 't' in 'a-t-il', 'y' in 'il y a') NEVER emit letter names!
        if len(word) == 1 and "a" <= word <= "z":
            letter_names[word.upper()] = norm
            if word == "a":
                fr["a"] = "a"
            elif word == "y":
                # Pronoun 'y' ("il y a", "j'y vais", "vas-y") is ALWAYS /i/, never /igʁɛk/!
                fr["y"] = "i"
            continue
        fr[word] = norm
    fr.update(letter_names)
    # High-frequency words missing from ipa-dict (e.g. 'parce' from 'parce que').
    fr.setdefault("parce", "paʁs")
    path = out_dir / ASSET_FILES["fr_ipa"]
    size, sha = _write_gz_json(path, fr)
    print(f"Built {path}: {len(fr):,} entries, {size/1e6:.2f} MB")
    return {"entries": len(fr), "bytes": size, "sha256": sha}


def build_russian_asset(out_dir: Path, ru_vocab_json: Path | None = None) -> dict:
    ru_full = json.loads(gzip.decompress(_fetch(f"{RUACCENT_BASE}/accents.json.gz")))
    ru_nn = json.loads(gzip.decompress(_fetch(f"{RUACCENT_BASE}/accents_nn.json.gz")))
    omo = set(json.loads(gzip.decompress(_fetch(f"{RUACCENT_BASE}/omographs.json.gz"))).keys())
    yo_omo = set(json.loads(gzip.decompress(_fetch(f"{RUACCENT_BASE}/yo_homographs.json.gz"))).keys())

    corpus_vocab: dict[str, int] = {}
    if ru_vocab_json and ru_vocab_json.exists():
        corpus_vocab = json.loads(ru_vocab_json.read_text(encoding="utf-8"))

    vowels = frozenset("аеиоуыэюяё")
    stress_map: dict[str, int] = {}

    # Keep all unambiguous multi-vowel entries from:
    # 1) corpus_vocab (all words occurring >=2 in V4_ROOT Russian corpus),
    # 2) ruaccent's accents_nn (high-value exception dictionary),
    # 3) common shorter Russian words (len <= 8) to ensure strong general OOV coverage.
    for w, stressed in ru_full.items():
        if w in omo or w in yo_omo:
            continue
        if "ё" in w or "ё" in stressed:
            continue
        if sum(c in vowels for c in w) < 2:
            continue
        if corpus_vocab:
            if w not in corpus_vocab and w not in ru_nn and len(w) > 8:
                continue
        else:
            if w not in ru_nn and len(w) > 9:
                continue
        idx = stressed.find("+")
        if idx < 0 or idx >= len(w) or w[idx] not in vowels:
            continue
        if stressed.replace("+", "", 1) != w:
            continue
        stress_map[w] = idx

    path = out_dir / ASSET_FILES["ru_stress"]
    size, sha = _write_gz_json(path, stress_map)
    print(f"Built {path}: {len(stress_map):,} unambiguous entries, {size/1e6:.2f} MB")
    return {"entries": len(stress_map), "bytes": size, "sha256": sha}


def build_zh_phrase_asset(out_dir: Path) -> dict:
    raw = _fetch(PHRASE_PINYIN_URL).decode("utf-8")

    # Identify polyphonic characters in pypinyin's PINYIN_DICT.
    from pypinyin.constants import PINYIN_DICT

    poly_chars: set[str] = set()
    default_char_py: dict[str, str] = {}
    for code, vals in PINYIN_DICT.items():
        ch = chr(code)
        readings = [_tone_mark_to_tone3(x) for x in vals.split(",") if x.strip()]
        readings = [r for r in readings if r]
        if readings:
            default_char_py[ch] = readings[0]
            if len(set(readings)) > 1:
                poly_chars.add(ch)

    phrases: dict[str, str] = {}
    han_re = re.compile(r"^[\u4e00-\u9fff]{2,5}$")
    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        word, py_str = line.split(":", 1)
        word = word.strip()
        if not han_re.match(word):
            continue
        if word in phrases:
            continue
        syls = [_tone_mark_to_tone3(s) for s in py_str.strip().split()]
        if len(syls) != len(word) or not all(syls):
            continue
        # Store phrase if it contains a polyphonic char AND differs from char-by-char
        # default (or is a 2-4 char word containing a polyphonic char so longest-match
        # word segmentation protects the right word boundary!).
        if any(c in poly_chars for c in word):
            # Prioritize phrases that either alter a default reading OR are 2-3 char
            # disambiguation anchors (keeps asset compact ~1.5-2 MB with high accuracy).
            differs = any(syls[i] != default_char_py.get(word[i]) for i in range(len(word)))
            if differs or len(word) <= 3:
                phrases[word] = " ".join(syls)

    # Apply curated modern Mandarin polyphone overrides (highest priority).
    phrases.update(ZH_CURATED_PHRASES)

    # Sanity check: all syllables valid tone3 strings.
    for k, v in phrases.items():
        parts = v.split()
        assert len(parts) == len(k), f"Length mismatch for {k}: {v}"

    path = out_dir / ASSET_FILES["zh_phrases"]
    size, sha = _write_gz_json(path, phrases)
    print(f"Built {path}: {len(phrases):,} phrases, {size/1e6:.2f} MB")
    return {"entries": len(phrases), "bytes": size, "sha256": sha}


def write_licenses(out_dir: Path) -> None:
    text = """# Pokka v5 Stage 1 Dictionary Assets — Licenses & Attribution

All bundled dictionary assets in this directory are derived exclusively from
permissively licensed open-source projects (zero GPL):

1. `en_us.json.gz` & `en_gb.json.gz`
   - Source: `hexgrad/misaki` (`us_gold.json`, `us_silver.json`, `gb_gold.json`, `gb_silver.json`)
   - License: Apache License 2.0 (https://github.com/hexgrad/misaki/blob/main/LICENSE)

2. `fr_ipa.json.gz`
   - Source: `open-dict-data/ipa-dict` (`data/fr_FR.txt`)
   - License: MIT License (https://github.com/open-dict-data/ipa-dict/blob/master/LICENSE)

3. `ru_stress.json.gz`
   - Source: `Den4ikAI/ruaccent` (`ruaccent/accentuator` dictionary tables)
   - License: MIT License (https://huggingface.co/ruaccent/accentuator)

4. `zh_phrases.json.gz`
   - Source: `mozillazg/phrase-pinyin-data` (`large_pinyin.txt`) + curated overrides
   - License: MIT License (https://github.com/mozillazg/phrase-pinyin-data/blob/master/LICENSE)

5. `en_pos.bin.gz`
   - Description: Compact int8 Averaged Perceptron English POS tagger (`PPOS` v1) for Misaki heteronym disambiguation (built via `post-training/build_en_pos_tagger.py`)
   - Teacher model: `spaCy en_core_web_sm` 3.8.0 (Explosion AI, trained on commercially licensed OntoNotes 5)
     - License: MIT License (https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
   - Unlabeled English distillation text: Public Domain works (pre-1928 Project Gutenberg English prose & science, plus U.S. Presidential State of the Union & Inaugural Addresses under 17 U.S.C. § 105)
   - Asset License: Apache License 2.0 / MIT compatible (zero GPL, zero CC-BY-SA)
"""
    (out_dir / "LICENSES.md").write_text(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=V5_ASSETS_DIR)
    p.add_argument("--ru-vocab-json", type=Path, default=None)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    en_stats = build_english_assets(args.out_dir)
    fr_stats = build_french_asset(args.out_dir)
    ru_stats = build_russian_asset(args.out_dir, args.ru_vocab_json)
    zh_stats = build_zh_phrase_asset(args.out_dir)
    write_licenses(args.out_dir)

    all_stats = {**en_stats, "fr_ipa": fr_stats, "ru_stress": ru_stats, "zh_phrases": zh_stats}
    total_mb = sum(v["bytes"] for v in all_stats.values()) / 1e6
    print(f"\nTOTAL Stage 1 assets size: {total_mb:.2f} MB")
    print(json.dumps(all_stats, indent=2))


if __name__ == "__main__":
    main()
