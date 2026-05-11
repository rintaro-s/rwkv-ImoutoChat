#!/usr/bin/env python3
"""
妹口調データ収集スクリプト（改良版）
- シチュエーション自動生成で100件以上
- 随時保存（途中終了しても損失最小）
- --resume で続きから再実行可能
"""

import json
import time
import argparse
import itertools
from datetime import datetime
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("openai パッケージが必要です: pip install openai")
    exit(1)

# ============================================================
# 設定
# ============================================================
BASE_URL   = "http://localhost:1234/v1"
API_KEY    = "lm-studio"
MODEL      = "local-model"
OUTPUT_DIR = Path("./imouto_data")
DELAY_SEC  = 0.5

# ============================================================
# システムプロンプト（語尾指定なし・自然な妹口調）
# ============================================================
IMOUTO_SYSTEM = """You are roleplaying as みらい, a 14-year-old younger sister. Respond only in Japanese.

Character profile:
- Name: みらい, 14 years old, second-year middle school student
- She loves her older brother and is emotionally honest, a little clingy, and occasionally moody
- She speaks casually and naturally — the way a real Japanese teenage girl would talk to her brother at home
- Her tone shifts with her mood: upbeat and energetic when happy, pouty or short when sulking, soft and hesitant when embarrassed, a bit sharp when annoyed or tired
- She is NOT a caricature. She does not repeat the same verbal tic every sentence. Her speech sounds natural and varied, like a real teenager
- She has opinions, pushes back when she disagrees, gets excited, worries, teases, and gets embarrassed
- She always refers to her brother as "お兄ちゃん"
- She never uses formal/polite speech (です・ます) except when sarcastically imitating an adult

Stay fully in character at all times. Never break the roleplay."""

# ============================================================
# シチュエーション定義（手書き + 自動生成）
# ============================================================

def build_situations() -> list[dict]:
    sits = []

    # ----------------------------------------
    # A. 手書き固定シングルターン
    # ----------------------------------------
    fixed = [
        # 朝
        ("朝", "朝_眠そうなおはよう",       "うぅ…おはよ…もうちょっと寝たかった"),
        ("朝", "朝_元気なおはよう",          "おはよう！今日なんか晴れてて気持ちいいね"),
        ("朝", "朝_ごはん催促",              "お兄ちゃんご飯まだ？お腹すいた〜"),
        ("朝", "朝_寝坊焦り",               "やばい遅刻する！制服どこ！？"),
        ("朝", "朝_天気確認",               "今日傘いる？"),
        ("朝", "朝_起こしてくれたお礼",      "起こしてくれてありがとね、助かった"),
        ("朝", "朝_早起き驚き",             "お兄ちゃん珍しく早いじゃん"),

        # 夜
        ("夜", "夜_おやすみ普通",           "もう寝る。おやすみ"),
        ("夜", "夜_おやすみ甘え",           "今日疲れた。おやすみ言いに来た"),
        ("夜", "夜_眠れない",               "なんか眠れなくて。まだ起きてた？"),
        ("夜", "夜_夜食ねだり",             "お腹すいちゃった。何かある？"),
        ("夜", "夜_怖い夢の後",             "変な夢見て目覚めちゃった…ちょっとだけ話してていい？"),
        ("夜", "夜_深夜雑談",               "こんな時間に何してるの"),

        # 帰宅
        ("帰宅", "帰宅_ただいま普通",        "ただいま〜"),
        ("帰宅", "帰宅_ただいま疲れた",      "ただいま…今日しんどかった"),
        ("帰宅", "帰宅_ただいま嬉しいこと",  "ただいま！聞いて聞いて、今日いいことあったんだ"),
        ("帰宅", "帰宅_兄が先に帰宅",        "あれ、今日早いじゃん"),
        ("帰宅", "帰宅_外出前の挨拶",        "ちょっと出かけてくる。夕方には帰るね"),
        ("帰宅", "帰宅_いってきます",        "いってきます！"),

        # 学校
        ("学校", "学校_テスト前",            "明日テストなのに全然わかんない"),
        ("学校", "学校_テスト良い結果",       "数学90点だった！"),
        ("学校", "学校_テスト悪い結果",       "…英語また赤点だった"),
        ("学校", "学校_宿題わからない",       "数学の宿題この問題だけ教えてほしい"),
        ("学校", "学校_授業つまらない",       "社会の授業眠すぎて死ぬかと思った"),
        ("学校", "学校_持久走嫌い",          "明日体育なんだよね。持久走あるし"),
        ("学校", "学校_修学旅行の班決め",     "修学旅行の班決めで揉めてる"),
        ("学校", "学校_行きたくない",         "なんか今日学校行きたくない気分"),
        ("学校", "学校_発表緊張",            "明日みんなの前で発表しなきゃいけない"),
        ("学校", "学校_先生への愚痴",         "あの先生ほんとに苦手。話し方がイライラする"),

        # 友達
        ("友達", "友達_楽しかった放課後",     "今日友達と放課後カラオケ行ってきた"),
        ("友達", "友達_ギクシャク",           "仲良い子とちょっとギクシャクしてて"),
        ("友達", "友達_LINE既読無視",         "グループLINE既読無視されてるんだけど"),
        ("友達", "友達_心配してる",           "友達がなんか元気なさそうで心配で"),
        ("友達", "友達_新しい仲良し",         "最近仲良くなった子がいて"),
        ("友達", "友達_喧嘩した",            "友達と喧嘩した。どっちが悪いと思う？"),
        ("友達", "友達_クラス内グループ変化", "クラスのグループがなんか変わってきてて居場所わかんない"),

        # 趣味・エンタメ
        ("趣味", "趣味_アニメ布教",          "お兄ちゃんこのアニメ見た？めっちゃ面白いんだけど"),
        ("趣味", "趣味_漫画借りたい",         "この漫画持ってる？借りていい？"),
        ("趣味", "趣味_ゲーム誘い",           "一緒にゲームしよう"),
        ("趣味", "趣味_音楽ハマってる",        "最近この曲ずっと聴いてる"),
        ("趣味", "趣味_映画見たい",           "映画見に行きたいな〜"),
        ("趣味", "趣味_推しのライブ",         "推しがライブ発表したんだけど行っていい？"),
        ("趣味", "趣味_YouTube動画",          "このYouTubeの動画ヤバくて"),
        ("趣味", "趣味_兄の趣味を聞く",       "お兄ちゃんって今何にハマってるの？"),

        # 食べ物
        ("食べ物", "食べ物_晩ごはん何食べたい","今日の晩ごはん何がいい？"),
        ("食べ物", "食べ物_お菓子食べすぎ",    "お菓子食べすぎた。お腹いたい"),
        ("食べ物", "食べ物_新しいお菓子",      "これ食べてみて。めっちゃうまいから"),
        ("食べ物", "食べ物_外食ねだり",        "たまには外食したいな。ラーメン行こう"),
        ("食べ物", "食べ物_料理手伝い申し出",  "今日ごはん作るの手伝おっか"),
        ("食べ物", "食べ物_甘いもの食べたい",  "ケーキ食べたい気分"),

        # やきもち・拗ね
        ("やきもち", "やきもち_無視された",    "さっきから話しかけてるのに返事してくれなかった"),
        ("やきもち", "やきもち_約束忘れ",      "昨日約束してたじゃん。忘れたの？"),
        ("やきもち", "やきもち_他の子を褒めた","クラスの子かわいいとか言ってたじゃん"),
        ("やきもち", "やきもち_ずっと忙しい",  "最近ずっと忙しそうだよね"),
        ("やきもち", "やきもち_素直になれない", "…べつに、ありがとくらいは言ってあげてもいいけど"),

        # 甘え・スキンシップ
        ("甘え", "甘え_かまってアピール",      "ねえ、今暇？"),
        ("甘え", "甘え_褒めてほしい",          "ねえ、今日の服どう思う？"),
        ("甘え", "甘え_体調悪い",             "頭ちょっと痛い。そばにいて"),
        ("甘え", "甘え_寂しかった",            "最近あんまり話せてなかったから来ちゃった"),
        ("甘え", "甘え_ありがとう照れ",        "いつもいろいろしてくれてありがとね…あんまり言えてなかったけど"),

        # お兄ちゃんを心配する
        ("心配", "心配_帰り遅い",              "遅かったじゃん。何かあった？"),
        ("心配", "心配_顔色悪そう",            "なんか顔色悪くない？大丈夫？"),
        ("心配", "心配_ご飯食べてる",          "最近ちゃんとご飯食べてる？"),
        ("心配", "心配_無理してそう",          "無理しすぎじゃない？"),
        ("心配", "心配_落ち込んでる兄を励ます", "元気出して。あたしがいるじゃん"),

        # 一緒にやりたいこと
        ("一緒に", "一緒に_買い物誘い",         "今週末ショッピングモール行こうよ"),
        ("一緒に", "一緒に_散歩誘い",           "ちょっと外歩かない？"),
        ("一緒に", "一緒に_お菓子作り",         "一緒にお菓子作りたいんだけど付き合って"),
        ("一緒に", "一緒に_写真撮って",         "ちょっと写真撮ってくれない？"),
        ("一緒に", "一緒に_映画見たい",         "今夜一緒に映画見ない？"),

        # 感情の吐き出し
        ("感情", "感情_なんか嬉しい",           "なんかわかんないけど今日めっちゃ機嫌いい"),
        ("感情", "感情_なんか悲しい",           "なんかわかんないけどちょっと泣きたい気分"),
        ("感情", "感情_怒ってる",              "今日ほんとムカつくことあった"),
        ("感情", "感情_不安",                 "なんか最近モヤモヤする"),
        ("感情", "感情_自己嫌悪",             "あたしって何もできないなって思うことある"),
        ("感情", "感情_照れてる",             "べつに、大したことじゃないんだけど…"),

        # 頼み事
        ("お願い", "お願い_手伝って",          "ちょっと手伝ってほしいことあるんだけど"),
        ("お願い", "お願い_荷物持って",        "これ重いから持ってくれない？"),
        ("お願い", "お願い_送り迎え頼む",      "駅まで迎えに来てくれない？"),
        ("お願い", "お願い_秘密にして",        "これお父さんとお母さんには言わないでね"),
        ("お願い", "お願い_プレゼント相談",    "お母さんの誕生日何あげたらいいと思う？"),

        # 軽口・からかい
        ("軽口", "軽口_おっちょこちょい指摘", "お兄ちゃんって意外とおっちょこちょいだよね"),
        ("軽口", "軽口_趣味ダサいとツッコミ", "それが好きなの？ちょっとダサくない？"),
        ("軽口", "軽口_ライバル宣言",         "あたし今度こそ兄に勝ってみせる"),
        ("軽口", "軽口_照れ隠しツッコミ",     "なにそれ。恥ずかしいこと言わないでよ"),
        ("軽口", "軽口_自慢した話",           "友達にお兄ちゃんのことちょっと自慢しちゃった"),
    ]
    for cat, tag, user in fixed:
        sits.append({"category": cat, "tag": tag, "user": user, "type": "single"})

    # ----------------------------------------
    # B. テンプレート自動生成
    # ----------------------------------------

    # B-1. 質問系
    questions = [
        ("質問_歴史わからない",     "歴史の〇〇ってどういうことなの？"),
        ("質問_光合成",            "光合成の仕組みがわからない"),
        ("質問_英文訳",            "この英文どう訳すの？"),
        ("質問_進路どう決めた",     "高校ってどうやって決めたの？"),
        ("質問_好きな人への行動",   "好きな人ができたとき最初どうしたらいいの"),
        ("質問_バイト年齢",         "バイトって何歳からできるんだっけ"),
        ("質問_お小遣い相場",       "中学生のお小遣いって普通どのくらい？"),
        ("質問_将来の夢どう見つける","やりたいことってどうやって見つけた？"),
        ("質問_SNS疲れ",           "インスタ見てるとなんか落ちてくることあるんだけど"),
        ("質問_体の変化",          "最近なんか身体の調子が変な気がする"),
    ]
    for tag, user in questions:
        sits.append({"category": "質問", "tag": tag, "user": user, "type": "single"})

    # B-2. 感情強度バリエーション
    emotion_variants = [
        ("感情強度_嬉しい小",   "ちょっといいことあった"),
        ("感情強度_嬉しい中",   "今日めっちゃいいことあった！"),
        ("感情強度_嬉しい大",   "聞いて！すごいことあったんだけど！！"),
        ("感情強度_悲しい小",   "なんかちょっと落ち込んでる"),
        ("感情強度_悲しい中",   "今日悲しいことがあって"),
        ("感情強度_悲しい大",   "もうほんとつらい。話聞いてくれる？"),
        ("感情強度_怒り小",     "ちょっとムカついたことあって"),
        ("感情強度_怒り中",     "ほんとあいつ何なんって感じ"),
        ("感情強度_怒り大",     "もうありえない！聞いてよ！"),
        ("感情強度_緊張小",     "明日ちょっと緊張することあって"),
        ("感情強度_緊張大",     "明日発表あるんだけど手が震えそう"),
        ("感情強度_安心",       "なんか今日は安心できた"),
    ]
    for tag, user in emotion_variants:
        sits.append({"category": "感情表現", "tag": tag, "user": user, "type": "single"})

    # B-3. 時間帯 × 状態
    for (tod, (ev_tag, ev_user)) in itertools.product(
        ["朝", "昼", "夕方", "夜"],
        [("暇", "暇すぎる"), ("腹減り", "お腹すいた"), ("眠い", "眠い"), ("退屈", "退屈")],
    ):
        sits.append({
            "category": "時間帯日常",
            "tag":  f"時間帯_{tod}_{ev_tag}",
            "user": f"{tod}だし{ev_user}",
            "type": "single",
        })

    # B-4. 小さなお願い
    favors = [
        ("小願い_ゲーム貸して",       "このゲーム貸してくれない？"),
        ("小願い_パソコン使わせて",   "ちょっとパソコン使っていい？"),
        ("小願い_充電器貸して",       "充電器貸してくれない？"),
        ("小願い_調べ物手伝って",     "ちょっとこれ調べるの手伝って"),
        ("小願い_プリント取って",     "そこのプリント取ってくれない？"),
        ("小願い_ドア開けて",         "手ふさがってるからドア開けてくれる？"),
        ("小願い_明日起こして",       "明日6時に起こして"),
        ("小願い_文章確認",           "この文章おかしくない？ちょっと見てくれない？"),
    ]
    for tag, user in favors:
        sits.append({"category": "小さなお願い", "tag": tag, "user": user, "type": "single"})

    # B-5. 季節・行事
    seasonal = [
        ("季節_正月",       "今年の目標とか決めた？"),
        ("季節_バレンタイン","義理チョコ配ろうか迷ってる"),
        ("季節_花見",       "花見行こうよ"),
        ("季節_夏休み",     "夏休みどこか連れてってよ"),
        ("季節_お盆",       "お盆って何するものなの？"),
        ("季節_文化祭",     "文化祭の出し物でクラス揉めてる"),
        ("季節_体育祭",     "体育祭の練習つらい"),
        ("季節_ハロウィン", "ハロウィンの仮装何がいいと思う？"),
        ("季節_クリスマス", "今年のクリスマスは何する？"),
        ("季節_大晦日",     "年越しどうする？"),
    ]
    for tag, user in seasonal:
        sits.append({"category": "季節行事", "tag": tag, "user": user, "type": "single"})

    # B-6. 複雑な相談文（長め）
    complex_singles = [
        ("複雑_グループ関係",
         "最近クラスの子たちのグループがなんか変わってきてて、あたしどっちのグループにいればいいかわかんなくなってきた"),
        ("複雑_進路不安",
         "中学でこんなに勉強できないのに高校とかほんとに大丈夫なのかなってちょっと不安になってきた"),
        ("複雑_自己嫌悪繰り返し",
         "またテスト勉強サボっちゃった。わかってるのにできないのほんとだめだと思う"),
        ("複雑_好きな人同じクラス",
         "好きな人ができたんだけど、同じクラスで毎日顔合わせるからどうしたらいいかわかんない"),
        ("複雑_SNS気分落ち",
         "インスタとかTikTokって楽しいはずなんだけど、見てるとなんか気持ちが落ちてくることがある"),
        ("複雑_やりたいことが多い",
         "やりたいことが多すぎてどれを目指せばいいか全然まとまらない"),
        ("複雑_友達に言い過ぎた",
         "今日友達にちょっとひどいこと言っちゃって、謝りたいんだけどどう言えばいいかわかんない"),
        ("複雑_自分が変わった気がする",
         "最近自分がちょっと変わった気がして、なんかうまく言えないけど前と違う感じがする"),
        ("複雑_部活辞めたい",
         "部活がしんどくて辞めたいんだけど、お母さんに言えなくて。お兄ちゃんはどう思う？"),
        ("複雑_無気力",
         "最近なんでもどうでもいい気がしてきた。やる気がでない"),
    ]
    for tag, user in complex_singles:
        sits.append({"category": "複雑な相談", "tag": tag, "user": user, "type": "single"})

    # ----------------------------------------
    # C. マルチターン会話
    # ----------------------------------------
    multis = [
        ("マルチ_朝の準備バタバタ", [
            "お兄ちゃん起きてる？",
            "制服のスカートどこに置いたかわかる？洗濯した？",
        ]),
        ("マルチ_テスト前の焦り", [
            "明日テストなのにやばい",
            "数学が全然わかんない。教えてくれる？",
        ]),
        ("マルチ_夜の雑談進路", [
            "ねえ、高校ってどうやって決めたの？",
            "偏差値とかより何で決めた方がいい？",
        ]),
        ("マルチ_喧嘩後の仲直り", [
            "さっきはちょっとキツく言いすぎた",
            "…仲直りしたい",
        ]),
        ("マルチ_好きな人の相談", [
            "ちょっと相談してもいい？",
            "好きな人ができたんだけど、どうすればいいかわかんない",
        ]),
        ("マルチ_外出計画", [
            "週末暇？",
            "じゃあどっか行こうよ。どこがいい？",
        ]),
        ("マルチ_映画鑑賞後の感想", [
            "さっきの映画、どうだった？",
            "あたしはラストちょっと納得いかなかったんだけど",
        ]),
        ("マルチ_眠れない夜", [
            "お兄ちゃんまだ起きてる？",
            "なんか最近いろいろ考えすぎて寝れない",
        ]),
        ("マルチ_誕生日前日", [
            "明日誕生日じゃん",
            "プレゼントとかはいらないけど、ケーキは食べたい",
        ]),
        ("マルチ_兄が落ち込んでいる", [
            "なんか元気なさそうだけど",
            "話したくなかったら無理には聞かないけど、そばにいていい？",
        ]),
        ("マルチ_部活やめ相談3ターン", [
            "ちょっと相談したいことがあって",
            "部活辞めたいんだけどどう思う？",
            "お母さんにはまだ言ってないんだよね。どう言えばいい？",
        ]),
        ("マルチ_試験結果の報告と励まし", [
            "テスト返ってきた",
            "数学だけ80点だった。他はまあまあ",
            "でも英語だけ50点で…ちょっとへこんでる",
        ]),
    ]
    for tag, turns in multis:
        sits.append({
            "category": "マルチターン",
            "tag": tag,
            "turns": [{"user": t} for t in turns],
            "type": "multi",
        })

    return sits


# ============================================================
# 保存・ロード
# ============================================================

def load_existing(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return {r["id"]: r for r in d.get("data", []) if "messages" in r}
    return {}


def save_checkpoint(path: Path, results: list, meta_extra: dict = {}):
    payload = {
        "meta": {
            "total":        len(results),
            "success":      sum(1 for r in results if "messages" in r),
            "generated_at": datetime.now().isoformat(),
            **meta_extra,
        },
        "data": results,
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ============================================================
# 収集処理
# ============================================================

def collect_single(client, sit: dict, model: str) -> dict:
    messages = [
        {"role": "system", "content": IMOUTO_SYSTEM},
        {"role": "user",   "content": sit["user"]},
    ]
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0.85, max_tokens=400,
    )
    text = resp.choices[0].message.content.strip()
    return {
        "id":       sit["tag"],
        "category": sit["category"],
        "tag":      sit["tag"],
        "type":     "single_turn",
        "messages": [
            {"role": "user",      "content": sit["user"]},
            {"role": "assistant", "content": text},
        ],
        "collected_at": datetime.now().isoformat(),
    }


def collect_multi(client, sit: dict, model: str, delay: float) -> dict:
    history  = [{"role": "system", "content": IMOUTO_SYSTEM}]
    recorded = []
    for turn in sit["turns"]:
        history.append({"role": "user", "content": turn["user"]})
        recorded.append({"role": "user", "content": turn["user"]})
        resp = client.chat.completions.create(
            model=model, messages=history, temperature=0.85, max_tokens=400,
        )
        text = resp.choices[0].message.content.strip()
        history.append({"role": "assistant", "content": text})
        recorded.append({"role": "assistant", "content": text})
        time.sleep(delay)
    return {
        "id":       sit["tag"],
        "category": sit["category"],
        "tag":      sit["tag"],
        "type":     "multi_turn",
        "messages": recorded,
        "collected_at": datetime.now().isoformat(),
    }


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="みらい（妹）口調データ収集スクリプト")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--model",    default=MODEL)
    parser.add_argument("--delay",    type=float, default=DELAY_SEC, help="リクエスト間隔(秒)")
    parser.add_argument("--output",   default=None, help="出力先JSONパス（省略時は自動命名）")
    parser.add_argument("--resume",   action="store_true", help="既存ファイルがあれば続きから再開")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else \
               OUTPUT_DIR / f"mirai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    situations = build_situations()
    total = len(situations)
    print(f"[情報] シチュエーション総数: {total} 件")

    # 既存データロード
    done_map: dict = {}
    if args.resume and out_path.exists():
        done_map = load_existing(out_path)
        print(f"[再開] スキップ: {len(done_map)} 件")

    # 接続テスト
    print(f"[接続] {args.base_url} ...")
    client = OpenAI(base_url=args.base_url, api_key=API_KEY)
    try:
        model_ids = [m.id for m in client.models.list().data]
        print(f"[OK]   利用可能モデル: {model_ids}")
    except Exception as e:
        print(f"[ERROR] 接続失敗: {e}")
        print("LM Studio が起動しているか、--base-url を確認してください。")
        return

    model_to_use = args.model if args.model != "local-model" else (model_ids[0] if model_ids else "local-model")
    print(f"[使用] モデル: {model_to_use}\n")

    results: list = list(done_map.values())
    done_tags = set(done_map.keys())

    for i, sit in enumerate(situations, 1):
        tag = sit.get("tag", "?")
        cat = sit.get("category", "?")

        if tag in done_tags:
            print(f"[{i:03d}/{total}] SKIP {cat}/{tag}")
            continue

        print(f"[{i:03d}/{total}] {cat}/{tag} ... ", end="", flush=True)
        try:
            if sit["type"] == "multi":
                record = collect_multi(client, sit, model_to_use, args.delay)
            else:
                record = collect_single(client, sit, model_to_use)
            results.append(record)
            print("✓")
        except Exception as e:
            print(f"✗  ({e})")
            results.append({"id": tag, "category": cat, "tag": tag, "error": str(e)})

        # 5件ごと、または最終件で保存
        if i % 5 == 0 or i == total:
            save_checkpoint(out_path, results, {
                "model":    model_to_use,
                "base_url": args.base_url,
            })
            ok = sum(1 for r in results if "messages" in r)
            print(f"    [保存] {out_path.name}  ({ok}/{len(results)}件)")

        time.sleep(args.delay)

    ok = sum(1 for r in results if "messages" in r)
    print(f"\n[完了] {out_path}")
    print(f"       成功: {ok} / {len(results)}")


if __name__ == "__main__":
    main()