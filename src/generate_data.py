"""生成 500 条合成电商售后工单（固定随机种子 42，完全可复现）。

重要说明：
- 本文件生成的全部文本都是「合成数据」，不来自任何真实用户、真实商家或真实平台。
- gold_* 标签由本文件的模板标签 + gold_needs_human() 规则函数生成，属于「模板规则标签」，
  不是真人标注，也不是真实业务中的标准答案。
- 生成逻辑：每个意图有若干「情境组」（情境 = 一类典型售后场景），每个情境组有多个
  同义改写模板；再叠加口语化、错别字、多诉求混杂、情绪/催促升级等扰动，避免一眼模板化。

运行方式：
    python src/generate_data.py
输出：
    data/tickets.csv
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

# 允许直接 `python src/generate_data.py` 运行（把项目根目录加入 sys.path）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config as cfg

# ===========================================================================
# 一、gold_needs_human = 是 的合成规则（写进数据字典，评测/测试都会复用）
# ===========================================================================
# 设计原则：宁可多转人工，也不能让高风险投诉被自动回复掉。
# 满足以下任意一条即 gold_needs_human = 是：
#   R1 紧急度为「高」（任何高紧急工单都建议人工兜底）
#   R2 文本含投诉/监管/法律/媒体曝光类关键词
#   R3 文本含人身安全 / 健康安全关键词
#   R4 文本含资金安全关键词（盗刷、被盗、被骗等）
#   R5 用户明确要求人工（转人工、人工客服、负责人等）
#   R6 大额退款纠纷：文本出现 ≥500 元金额，且含拒绝退款/拖延退款/赔偿类关键词
#   R7 多次反馈未解决：文本含第三次、好几次、联系很多次、一直没人处理等
ESCALATION_KEYWORDS = [
    "投诉", "12315", "消协", "消费者协会", "市场监管", "工商局",
    "律师", "起诉", "法院", "报警", "曝光", "媒体", "举报", "维权",
]
SAFETY_KEYWORDS = [
    "漏电", "起火", "自燃", "爆炸", "冒烟", "焦味", "烫伤",
    "过敏", "住院", "食物中毒", "受伤", "安全隐患", "触电", "起疹子",
]
FUND_SAFETY_KEYWORDS = [
    "盗刷", "被盗", "被骗", "资金安全", "信息泄露", "不是我操作的", "莫名扣款",
]
HUMAN_REQUEST_KEYWORDS = [
    "转人工", "人工客服", "人工服务", "人工入口", "真人", "找人工",
    "找你们领导", "找领导", "负责人", "店长", "不要机器人", "别用机器人", "别让机器人",
]
REFUND_DISPUTE_KEYWORDS = [
    "拒绝退款", "拒绝退", "不给退", "不给退款", "一直不退", "不退钱", "不退款",
    "拖延退款", "拒绝售后", "不给处理", "赔偿", "拖着",
]
REPEAT_KEYWORDS = [
    "第三次", "第3次", "好几次", "好多次", "联系很多次", "联系了好几次",
    "反映了多次", "反映多次", "找了多次", "一直没人处理", "一直没人管",
    "一直没人理", "一直没人审核", "至今没解决", "还没解决", "还没人处理", "多次联系",
]
BIG_AMOUNT_THRESHOLD = 500  # 元
_AMOUNT_PATTERN = re.compile(r"(?:¥\s*(\d{3,5})|花\s*了?\s*(\d{3,5})|(\d{3,5})\s*元|(\d{3,5})\s*块)")

RULE_DESCRIPTION = """gold_needs_human = 是 的规则（满足任意一条）：
R1 紧急度为「高」；
R2 文本含投诉/监管/法律/媒体类关键词（投诉、12315、消协、市场监管、律师、起诉、报警、曝光、媒体、举报等）；
R3 文本含人身/健康安全关键词（漏电、起火、自燃、爆炸、冒烟、过敏、烫伤、住院、受伤、安全隐患等）；
R4 文本含资金安全关键词（盗刷、被盗、被骗、资金安全、信息泄露、不是我操作的等）；
R5 用户明确要求人工（转人工、人工客服、人工入口、真人、找人工、负责人、店长、别用机器人等）；
R6 大额退款纠纷：文本出现 ≥500 元金额，且含拒绝退款/拖延退款/赔偿类关键词；
R7 多次反馈未解决：文本含第三次、好几次、联系很多次、一直没人处理、至今没解决等；
以上都不满足则为「否」。该规则是合成标签规则，不是真人标注。"""


def extract_amounts(text: str) -> list[int]:
    """从文本里提取金额（元），用于 R6 规则。"""
    amounts: list[int] = []
    for m in _AMOUNT_PATTERN.finditer(text):
        for g in m.groups():
            if g:
                amounts.append(int(g))
    return amounts


def rule_needs_human(text: str, urgency: str) -> str:
    """按上面的 R1–R7 规则推导 gold_needs_human（返回「是」/「否」）。

    注意：这个函数直接读文本和紧急度，测试会用它校验 tickets.csv 的标签一致性。
    """
    if urgency == "高":  # R1
        return "是"
    if any(k in text for k in ESCALATION_KEYWORDS):  # R2
        return "是"
    if any(k in text for k in SAFETY_KEYWORDS):  # R3
        return "是"
    if any(k in text for k in FUND_SAFETY_KEYWORDS):  # R4
        return "是"
    if any(k in text for k in HUMAN_REQUEST_KEYWORDS):  # R5
        return "是"
    if any(a >= BIG_AMOUNT_THRESHOLD for a in extract_amounts(text)) and any(
        k in text for k in REFUND_DISPUTE_KEYWORDS
    ):  # R6
        return "是"
    if any(k in text for k in REPEAT_KEYWORDS):  # R7
        return "是"
    return "否"


# ===========================================================================
# 二、文本素材：商品、金额、快递
# ===========================================================================
PRODUCTS = [
    "蓝牙耳机", "运动鞋", "保温杯", "充电宝", "四件套", "电饭煲", "补水面膜",
    "手机壳", "猫粮", "台灯", "羽绒服", "机械键盘", "儿童水杯", "咖啡豆",
    "吹风机", "行李箱", "洗发水", "数据线", "瑜伽垫", "电动牙刷",
]
AMOUNTS = [39, 59, 89, 129, 199, 299, 399, 499, 699, 999]
BIG_AMOUNTS = [599, 699, 799, 899, 999, 1299]  # 用于「大额退款纠纷」情境（≥500 元）
COURIERS = ["中通", "圆通", "韵达", "申通", "极兔", "顺丰", "邮政"]
SPECS = ["大号", "小号", "黑色", "白色", "升级款", "标准款"]
# 场景专属商品池：避免「机械键盘过期」「机械键盘导致皮肤过敏」这类不真实搭配
SKIN_PRODUCTS = ["补水面膜", "洗发水", "儿童水杯"]
ELEC_PRODUCTS = ["充电宝", "吹风机", "电饭煲", "台灯", "数据线", "电动牙刷"]
FOOD_PRODUCTS = ["猫粮", "咖啡豆", "坚果礼盒", "茶叶"]
GIFT_PRODUCTS = ["保温杯", "四件套", "台灯", "电动牙刷", "行李箱", "羽绒服"]
SIZE_PRODUCTS = ["运动鞋", "羽绒服", "行李箱", "瑜伽垫", "四件套"]

# ===========================================================================
# 三、情境模板（每个意图若干情境组，每组多个同义改写模板）
#     占位符：{p}商品 {n}天数 {c}快递 {amt}金额 {bigamt}大额 {spec}规格
# ===========================================================================
SITUATIONS: dict[str, list[dict]] = {
    "物流配送": [
        {
            "name": "物流停滞/不更新", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "我的{p}发货{n}天了，物流信息一直停在{c}不动，怎么回事",
                "{p}的快递{n}天没更新了，是不是丢件了",
                "单号一直查不到物流，{p}到底发没发货啊",
                "物流停在同一个地方{n}天了，我的{p}什么时候能到",
                "都{n}天了{c}那边还没动静，{p}是卡在哪了",
            ],
        },
        {
            "name": "丢件/送错/未收到", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "快递显示已签收，但我根本没收到{p}，放哪了",
                "包裹送错地址了，我买的{p}，收到的是别人的东西",
                "快递员把{p}放在门口，回来就找不到了",
                "显示派送中，等了{n}天也没人送过来，{p}是不是丢了",
                "物流写着本人签收，可我人在家根本没见到{p}",
            ],
        },
        {
            "name": "催派送（中紧急）", "sentiment": "中性", "urgency": "中", "escalatable": False,
            "templates": [
                "{p}已经到本地网点了，麻烦尽快派送，周末要用",
                "麻烦帮我催一下快递，{p}等着用呢，谢谢",
                "能帮我联系下{c}吗，{p}在网点停了一天了",
            ],
        },
        {
            "name": "催派送（高紧急）", "sentiment": "不满", "urgency": "高", "escalatable": False,
            "templates": [
                "很着急，明天就要用{p}，能帮忙催下{c}吗",
                "急用{p}，能不能联系快递今天送到，等不了",
                "{p}今天必须拿到，麻烦马上帮我催一下",
            ],
        },
        {
            "name": "快递员态度差", "sentiment": "愤怒", "urgency": "中", "escalatable": False,
            "templates": [
                "快递员态度特别差，把{p}直接扔在门口就走了",
                "送{p}的快递员打电话骂人，什么服务态度",
                "快递不送货上门还凶人，说让我自己下楼拿{p}",
            ],
        },
        {
            "name": "物流顺利/表扬", "sentiment": "满意", "urgency": "低", "escalatable": False,
            "templates": [
                "物流很快，{p}昨天下单今天就到了，谢谢",
                "快递小哥送货上门还帮忙搬，{p}完好无损，好评",
                "这次{c}速度真不错，{p}包装也很严实",
            ],
        },
        {
            "name": "物流时效咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "请问我的{p}大概几天能到？不着急。",
                "想问下{p}一般用哪个快递发货，大概几天到",
            ],
        },
    ],
    "商品质量": [
        {
            "name": "质量瑕疵", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "买的{p}用了两天就坏了，质量也太差了吧",
                "收到的{p}有明显划痕，包装都是破的，这也能发货",
                "{p}打开就有一股异味，做工很粗糙，失望",
                "这个{p}刚用一次就开线了，怎么回事",
                "{p}用了一次按键就失灵了，质量堪忧",
            ],
        },
        {
            "name": "假货/与描述不符", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "感觉这个{p}是假货，包装和专柜完全不一样",
                "详情页写的是加厚款，收到的{p}薄得跟纸一样",
                "{p}和图片差别太大了，颜色材质都对不上",
                "买的是正品{p}，发过来的连防伪码都查不到",
            ],
        },
        {
            "name": "安全/健康问题（高紧急）", "sentiment": "愤怒", "urgency": "高", "escalatable": False,
            "templates": [
                "用了这个{skin}之后皮肤过敏，又红又痒，太吓人了",
                "{elec}充电的时候发烫还冒烟，差点出事，你们怎么敢卖",
                "孩子用了{skin}之后手上起疹子，是不是有安全问题",
                "{elec}一插电就漏电，把人电了一下，必须给个说法",
            ],
        },
        {
            "name": "食品/日用品变质（高紧急）", "sentiment": "不满", "urgency": "高", "escalatable": False,
            "templates": [
                "{food}收到就发霉了，保质期也过期了，这还能吃吗",
                "买的{food}里面有小虫子，太恶心了，必须处理",
                "{food}到手已经过期两个月了，你们拿过期货糊弄人？",
            ],
        },
        {
            "name": "轻微瑕疵（可补发）", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "东西整体还行，就是{p}有点小瑕疵，能补发一个吗",
                "{p}有个小磕碰，不影响用，问问能不能换",
                "{p}外观有点小问题，其他地方都挺好，看怎么处理",
            ],
        },
    ],
    "退换退款": [
        {
            "name": "正常退货/换货咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "我不想要这个{p}了，已经申请退货，多久能退款",
                "{p}还没拆封，想直接退掉，怎么操作",
                "尺码不合适，想把{p}换成大一号的，怎么换",
                "请问{p}退货需要保留吊牌吗，流程是啥",
            ],
        },
        {
            "name": "退款未到账", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "退货签收{n}天了，退款还没到账，一直显示处理中",
                "{p}已经退回去了，退款怎么还没到，能给个准信吗",
                "退款申请提交{n}天了没人审核，一直卡在那",
                "{p}退货成功{n}天了，钱还没退回来",
            ],
        },
        {
            "name": "大额退款纠纷（拒绝/拖延）", "sentiment": "愤怒", "urgency": "高", "escalatable": False,
            "templates": [
                "商家拒绝退款，说超过时间了，{bigamt}块呢，我要投诉",
                "花{bigamt}元买的{p}有问题，申请退款被拒，商家一直拖",
                "{bigamt}元的订单退款拖了{n}天，商家不给退，太气人了",
                "退货寄回去了商家说没收到，{bigamt}块的退款不给退，我要找负责人",
            ],
        },
        {
            "name": "大额退款拖延（中紧急但金额大）", "sentiment": "不满", "urgency": "中", "escalatable": False,
            "templates": [
                "{bigamt}元的{p}退货商家已签收，退款一直不退，拖了{n}天",
                "花{bigamt}元买的{p}，商家不给退款也不给换，一直拖着",
                "{bigamt}元的退款申请一直卡着，商家拖着不处理",
                "买{p}花了{bigamt}，退货签收后商家一直不退钱",
            ],
        },
        {
            "name": "退换货运费/流程", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "退货要自己出运费吗，{p}还没拆封",
                "请问{p}换货的运费谁出，流程怎么走",
                "{p}不合适想退货，运费险能赔多少",
            ],
        },
        {
            "name": "换货进度慢", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "{p}换货申请提交两天了没动静，麻烦看下",
                "换货的{p}什么时候能寄回来，等着用",
                "换货单号一直查不到，{p}到底寄没寄",
            ],
        },
    ],
    "价格优惠": [
        {
            "name": "价保/降价补差", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "刚买完{p}就降价了，能补差价吗",
                "昨天{amt}买的{p}，今天就便宜了30，心里不舒服",
                "{p}买完第二天就搞活动，差价能退吗",
                "才买了两天的{p}降了50块，能申请价保吗",
            ],
        },
        {
            "name": "优惠券用不了", "sentiment": "不满", "urgency": "低", "escalatable": False,
            "templates": [
                "优惠券领了但是下单用不了，怎么回事",
                "满减券明明在账户里，结算的时候就是不显示",
                "优惠券提示已使用，但我根本没下过单",
                "用券下单一直提示不满足条件，到底要买多少",
            ],
        },
        {
            "name": "活动规则疑问", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "页面写满300减50，为什么结算没减，骗人的吧",
                "活动写着前100名半价，我怎么没享受到",
                "宣传说第二件半价，结算两件还是原价加起来",
                "活动页面写的赠品和实际规则不一样，到底按哪个",
            ],
        },
        {
            "name": "赠品/直播间差价", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "买{p}的时候说送赠品，收到没有，客服说送完了",
                "直播间说便宜20，结果下单还是原价",
                "直播间主播说有专属券，我点进去根本没有",
            ],
        },
        {
            "name": "价格满意", "sentiment": "满意", "urgency": "低", "escalatable": False,
            "templates": [
                "这次活动{amt}买到{p}，很划算，满意",
                "客服帮我算了最优优惠，省了不少，谢谢",
                "比价了好几家，这里最便宜，{p}也很不错",
            ],
        },
    ],
    "发票报销": [
        {
            "name": "开票咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "刚买了{p}，怎么开电子发票，公司要报销",
                "请问{p}的发票怎么申请，可以开公司抬头吗",
                "下单的时候忘记填开票信息了，还能补开吗",
            ],
        },
        {
            "name": "发票开错/未收到", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "发票抬头开错了，能重新开一张吗",
                "申请开票好几天了，发票一直没发到邮箱",
                "发票上的金额和订单对不上，差了20块",
                "发票的税号写错了，报销被财务打回来了",
            ],
        },
        {
            "name": "报销时间紧急", "sentiment": "中性", "urgency": "高", "escalatable": False,
            "templates": [
                "发票今天下班前必须交，麻烦尽快开一下",
                "报销截止到今天，{p}的发票能不能马上开出来",
                "财务说今天再交不上发票这个月就报不了了，麻烦加急",
            ],
        },
        {
            "name": "发票内容/专票咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "发票能开办公用品吗，写明细还是大类",
                "公司报销要求专票，{p}可以开专票吗",
                "电子发票和纸质发票报销有区别吗，能开哪种",
            ],
        },
        {
            "name": "催促开票（多日未开）", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "申请开票{n}天了还没开，报销都要来不及了",
                "催了好几次发票一直没开出来，到底什么时候能好",
                "{p}的发票申请提交一周了还在处理中，麻烦看下",
            ],
        },
    ],
    "支付账号": [
        {
            "name": "支付失败", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "付款一直提示失败，换了两张卡都不行",
                "用微信支付买{p}，一直显示系统繁忙，付不了",
                "下单后支付页面打不开，试了两次都不行",
                "银行卡明明有钱，支付{p}的时候就是扣款失败",
            ],
        },
        {
            "name": "重复扣款", "sentiment": "不满", "urgency": "高", "escalatable": False,
            "templates": [
                "订单扣了两次钱，多扣了一笔{amt}，什么时候退",
                "付了{amt}，银行卡显示扣了两笔，赶紧处理一下",
                "同一笔{p}的订单被扣了两次款，多扣的{amt}怎么办",
            ],
        },
        {
            "name": "账号被盗/资金安全", "sentiment": "愤怒", "urgency": "高", "escalatable": False,
            "templates": [
                "账号被盗了，有人用我的账号下了好几单，还扣了{amt}",
                "手机收到好几条不是我操作的扣款短信，账号是不是被盗了",
                "莫名其妙被扣了{amt}，我根本没买过这个{p}，是不是信息泄露了",
                "今天发现账号里有陌生订单，还绑了别人的收货地址",
            ],
        },
        {
            "name": "支付方式/分期咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "想买{p}，为什么花呗分期用不了",
                "支付的时候能用优惠券和积分一起抵吗",
                "请问{p}支持货到付款吗，怎么选支付方式",
            ],
        },
        {
            "name": "账号登录/冻结", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "手机号换了登不上账号，订单都看不到了",
                "账号突然被冻结，里面的优惠券也用不了",
                "换个手机登录就要验证码，验证码还一直收不到",
            ],
        },
        {
            "name": "支付问题要求人工", "sentiment": "不满", "urgency": "中", "escalatable": False,
            "templates": [
                "支付问题找了半天都是机器人，麻烦转人工客服",
                "别让机器人回复了，找人工客服处理我的支付问题",
                "支付异常没人管，我要找人工服务",
            ],
        },
    ],
    "售前咨询": [
        {
            "name": "规格/材质咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "请问{sizep}有没有大一号的，什么材质",
                "{gift}适合送长辈吗，会不会太小",
                "想问下{p}的具体尺寸和重量是多少",
                "{p}和{spec}那款有什么区别，哪款更耐用",
            ],
        },
        {
            "name": "库存/发货咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "现在下单{p}什么时候能发货，能指定快递吗",
                "请问{p}还有货吗，{spec}的要等多久",
                "想问下{p}补货要多久，可以到货提醒吗",
            ],
        },
        {
            "name": "使用/兼容咨询", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "{p}支持安卓手机吗，怎么清洗保养",
                "这个{p}能带上飞机吗，需要托运吗",
                "第一次用{p}，说明书看不懂，能发个教程吗",
            ],
        },
        {
            "name": "对比推荐", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "想买来送人，{gift}和另一款哪个更合适",
                "第一次买{p}，有什么推荐的吗",
                "预算三百以内，{p}值得买吗",
            ],
        },
        {
            "name": "急用咨询（中紧急）", "sentiment": "中性", "urgency": "中", "escalatable": False,
            "templates": [
                "明天要送人，现在买{gift}来得及吗",
                "后天出门要用{p}，现在下单能赶上吗",
                "周末要用，今天下单{p}能发顺丰吗",
            ],
        },
        {
            "name": "急用咨询（高紧急）", "sentiment": "中性", "urgency": "高", "escalatable": False,
            "templates": [
                "今晚就要用，现在下单{p}能马上发货吗",
                "{p}明天一早必须用，今天能不能加急发出去",
            ],
        },
        {
            "name": "售前满意", "sentiment": "满意", "urgency": "低", "escalatable": False,
            "templates": [
                "客服推荐很专业，已经下单{p}了，谢谢",
                "问了好多问题客服都很耐心，{p}已经买了",
                "客服讲解很清楚，{p}看起来不错，好评",
            ],
        },
    ],
    "其他": [
        {
            "name": "模糊说不清问题", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "你们这个订单搞半天也没弄明白，一会儿让找这个一会儿让找那个",
                "我就想问下我那个事到底怎么样了，都多久了也没个说法",
                "到底要找谁处理啊，问了好几个人都说不归他们管",
                "我的问题到现在都没人给个明确答复，到底怎么办",
            ],
        },
        {
            "name": "会员/积分", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "会员积分怎么兑换，在哪里看",
                "会员等级怎么升，有什么权益",
                "请问怎么绑定会员卡，有什么新人福利",
            ],
        },
        {
            "name": "积分异常（不满）", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "积分突然清零了，之前攒了好久的",
                "会员权益怎么突然变了，之前说好的折扣没了",
                "我的积分明明够兑换了，怎么一直显示不足",
            ],
        },
        {
            "name": "建议/表扬", "sentiment": "满意", "urgency": "低", "escalatable": False,
            "templates": [
                "整体体验还不错，希望包装能更环保一点",
                "一直在你们家买东西，App挺好用的，提个小建议",
                "东西和服务都挺好的，就是希望物流能再快点，谢谢",
            ],
        },
        {
            "name": "建议（中性）", "sentiment": "中性", "urgency": "低", "escalatable": False,
            "templates": [
                "建议搜索功能加个筛选条件，找商品不太方便",
                "希望多上一些大码的款，选择有点少",
                "能不能增加一个订单合并发货的功能",
            ],
        },
        {
            "name": "平台体验吐槽", "sentiment": "愤怒", "urgency": "中", "escalatable": False,
            "templates": [
                "你们客服排队等了半小时都没人理，什么破平台",
                "App一直闪退，想找人工入口都找不到",
                "页面一直转圈圈，优惠券也领不了，体验太差了",
            ],
        },
        {
            "name": "多诉求混杂无法归类", "sentiment": "不满", "urgency": "中", "escalatable": True,
            "templates": [
                "物流慢就算了，东西还有问题，退款也没人管",
                "我问退款，客服让我找物流，物流又让我找商家，到底谁管",
                "又是发货慢又是赠品没给，找客服还一直排队",
                "订单显示发货了又显示取消，钱也扣了，到底以哪个为准",
            ],
        },
        {
            "name": "多次反馈未解决（中紧急）", "sentiment": "不满", "urgency": "中", "escalatable": False,
            "templates": [
                "这个问题我联系很多次了，一直没人处理",
                "反映了多次都没人回复，到底有没有人管",
                "已经第三次来问了，至今没解决",
            ],
        },
    ],
}


# ===========================================================================
# 四、文本扰动素材：口语化、错别字、多诉求混杂、升级转人工
# ===========================================================================
POLITE_PREFIXES = ["你好，", "客服你好，", "在吗？", "麻烦看下，", "请问一下，"]
ANGRY_PREFIXES = ["真是服了，", "无语，", "气死了，"]
NEUTRAL_SUFFIXES = ["谢谢", "麻烦了", "麻烦回复一下"]
COMPLAINT_SUFFIXES = ["麻烦给个说法", "到底能不能解决", "麻烦尽快处理"]
# 升级句：追加后一律把紧急度提到「高」，并（按句意）把情绪提到「愤怒」，属于「宁可多转人工」
ESCALATION_SUFFIXES = [
    ("如果今天不解决我就投诉到12315", "愤怒"),
    ("已经第三次联系了还是没人处理", "不满"),
    ("麻烦转人工客服，不要机器人回复", "不满"),
    ("我要找你们负责人，给个明确说法", "不满"),
    ("再这样我就去平台投诉曝光了", "愤怒"),
    ("再不处理我就去消协投诉", "愤怒"),
]
# 多诉求混杂：在主诉求后面顺带提一个其他意图的小问题（不改变 gold_intent）
SECONDARY_CLAUSES = [
    ("另外想问下发票怎么开", "发票报销"),
    ("顺便问下优惠券怎么领", "价格优惠"),
    ("另外想确认下什么时候能发货", "物流配送"),
    ("另外想问下这个和另一款有什么区别", "售前咨询"),
    ("还有个订单想退货，流程是怎样的", "退换退款"),
    ("对了，支付的时候能用花呗吗", "支付账号"),
    ("顺便问下积分怎么兑换", "其他"),
    ("另外一般几天能送到", "物流配送"),
]
# 口语化替换（让文本不那么书面）
COLLOQUIAL_MAP = {
    "怎么办": "咋办",
    "为什么": "为啥",
    "怎么回事": "咋回事",
    "怎么样": "咋样",
    "一会儿": "一会",
    "一下子": "一下",
}
# 错别字替换（模拟真实用户打错字；每张工单随机命中 0–2 处）
TYPO_MAP = {
    "客服": "客福",
    "退款": "退宽",
    "快递": "快弟",
    "发票": "发飘",
    "优惠券": "优惠卷",
    "账号": "帐号",
    "已经": "以经",
    "一直": "一只",
    "收到": "收道",
    "订单": "定单",
    "支付": "支拂",
    "质量": "质亮",
    "地址": "地止",
    "请问": "清问",
    "麻烦": "麻饭",
    "退货": "退或",
    "换货": "换或",
    "活动": "活洞",
    "物流": "物留",
}
SENTIMENT_ORDER = ["满意", "中性", "不满", "愤怒"]


def _upgrade_sentiment(current: str, target: str) -> str:
    """把情绪提升到两者中更负面的那个（不会把愤怒降级成不满）。"""
    return current if SENTIMENT_ORDER.index(current) >= SENTIMENT_ORDER.index(target) else target


def _fill_template(template: str, rng: random.Random) -> str:
    """把模板里的占位符替换成随机商品/天数/快递/金额。"""
    return template.format(
        p=rng.choice(PRODUCTS),
        n=rng.choice([2, 3, 4, 5, 6, 7, 8, 10]),
        c=rng.choice(COURIERS),
        amt=rng.choice(AMOUNTS),
        bigamt=rng.choice(BIG_AMOUNTS),
        spec=rng.choice(SPECS),
        skin=rng.choice(SKIN_PRODUCTS),
        elec=rng.choice(ELEC_PRODUCTS),
        food=rng.choice(FOOD_PRODUCTS),
        gift=rng.choice(GIFT_PRODUCTS),
        sizep=rng.choice(SIZE_PRODUCTS),
    )


def _apply_replacements(text: str, mapping: dict[str, str], rng: random.Random, max_hits: int) -> str:
    """按概率把文本中的若干词替换成变体（口语化/错别字）。"""
    hits = [k for k in mapping if k in text]
    if not hits:
        return text
    rng.shuffle(hits)
    for key in hits[:max_hits]:
        text = text.replace(key, mapping[key])
    return text


def _finalize_punctuation(text: str, sentiment: str, urgency: str) -> str:
    """收尾：统一句末标点，让文本更像真实聊天消息，也避免出现问句没问号。"""
    text = text.strip()
    if text and text[-1] in "。？！":
        return text
    # 只看最后一句（最后一个句号/问号/叹号之后的部分），避免前面的问句影响整句标点
    last_sentence = re.split(r"[。？！]", text)[-1]
    question_markers = ("吗", "怎么", "为什么", "哪里", "多少", "几个", "多久", "几天能", "什么时候", "哪款", "能不能", "是不是", "有没有", "值得", "啥")
    if any(m in last_sentence for m in question_markers):
        return text + "？"
    if urgency == "高" or sentiment == "愤怒":
        return text + "！"
    return text + "。"



def compose_ticket(rng: random.Random, intent: str) -> dict:
    """生成一条工单（文本 + 模板标签），并叠加升级/混合诉求/口语/错别字扰动。"""
    situation = rng.choice(SITUATIONS[intent])
    template = rng.choice(situation["templates"])
    core = _fill_template(template, rng)
    sentiment: str = situation["sentiment"]
    urgency: str = situation["urgency"]

    # 1) 升级：部分「不满 + 中/低紧急」工单追加投诉/转人工/找负责人/多次反馈句
    if situation.get("escalatable") and rng.random() < 0.22:
        suffix, min_sentiment = rng.choice(ESCALATION_SUFFIXES)
        core = core.rstrip("。？！") + "。" + suffix
        urgency = "高"
        sentiment = _upgrade_sentiment(sentiment, min_sentiment)

    # 2) 前缀：模拟不同用户的说话习惯（取决于最终情绪/紧急度）
    prefix = ""
    if urgency == "高" and rng.random() < 0.25:
        prefix = "急！"
    elif sentiment == "愤怒" and rng.random() < 0.20:
        prefix = rng.choice(ANGRY_PREFIXES)
    elif sentiment != "满意" and rng.random() < 0.30:
        prefix = rng.choice(POLITE_PREFIXES)

    # 3) 先给主诉求收尾标点，抱怨类用户可能再补一句「麻烦给个说法」
    core = _finalize_punctuation(core, sentiment, urgency)
    if sentiment not in ("满意", "中性") and rng.random() < 0.35:
        core = core.rstrip("。？！") + "，" + rng.choice(COMPLAINT_SUFFIXES)
        core = _finalize_punctuation(core, sentiment, urgency)

    # 4) 多诉求混杂：约 10% 工单在最后顺带提一个其他意图的小问题（gold_intent 仍按主诉求）
    if rng.random() < 0.10:
        candidates = [c for c in SECONDARY_CLAUSES if c[1] != intent]
        clause, _ = rng.choice(candidates)
        if core[-1] not in "。？！":
            core += "。"
        core = core + _finalize_punctuation(clause, "中性", "低")

    # 5) 礼貌结尾（谢谢/麻烦了）：单独成句，且避免和正文里已有的「谢谢」重复
    suffix = ""
    if sentiment in ("满意", "中性") and rng.random() < 0.35:
        polite = rng.choice(NEUTRAL_SUFFIXES)
        if polite not in core:
            suffix = polite + "。"

    text = prefix + core + suffix

    # 4) 口语化 / 错别字
    if rng.random() < 0.25:
        text = _apply_replacements(text, COLLOQUIAL_MAP, rng, max_hits=2)
    if rng.random() < 0.16:
        text = _apply_replacements(text, TYPO_MAP, rng, max_hits=2)

    return {"text": text, "sentiment": sentiment, "urgency": urgency}


def _choose_channel(rng: random.Random, intent: str, needs_human: str) -> str:
    """渠道分布：需要转人工的更多来自工单；质量/价格吐槽更多来自商品评价。"""
    if needs_human == "是":
        return rng.choices(cfg.CHANNELS, weights=[0.65, 0.30, 0.05], k=1)[0]
    if intent in ("商品质量", "价格优惠"):
        return rng.choices(cfg.CHANNELS, weights=[0.10, 0.35, 0.55], k=1)[0]
    return rng.choices(cfg.CHANNELS, weights=[0.15, 0.60, 0.25], k=1)[0]


def generate_data(seed: int = cfg.SEED) -> pd.DataFrame:
    """生成 500 条合成工单 DataFrame（同一 seed 结果完全一致）。

    - 8 个 intent 尽量均衡：500 = 8×62 + 4，所以前 4 个意图各 63 条，其余各 62 条；
    - 每个意图内部：63 条 → 50 dev + 13 test；62 条 → 50 dev + 12 test；
      因此 dev 恰好 400 条、test 恰好 100 条，且 test 对 8 类 intent 分层覆盖。
    """
    rng = random.Random(seed)
    base, rem = divmod(cfg.N_TOTAL, len(cfg.INTENTS))
    counts = {intent: base + (1 if i < rem else 0) for i, intent in enumerate(cfg.INTENTS)}

    all_rows: list[dict] = []
    seen_texts: set[str] = set()
    for intent in cfg.INTENTS:
        n = counts[intent]
        n_test = cfg.N_TEST // len(cfg.INTENTS) + (1 if n > base else 0)
        n_dev = n - n_test
        rows: list[dict] = []
        for _ in range(n):
            # 去重：避免出现一模一样的文本（最多重试 30 次）
            for _attempt in range(30):
                item = compose_ticket(rng, intent)
                if item["text"] not in seen_texts:
                    break
            seen_texts.add(item["text"])
            needs_human = rule_needs_human(item["text"], item["urgency"])
            rows.append(
                {
                    "text": item["text"],
                    "channel": _choose_channel(rng, intent, needs_human),
                    "split": None,
                    "gold_intent": intent,
                    "gold_sentiment": item["sentiment"],
                    "gold_urgency": item["urgency"],
                    "gold_needs_human": needs_human,
                }
            )
        # 意图内部打乱后切分 dev / test，保证 test 对每个意图都有覆盖
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            row["split"] = "test" if i < n_test else "dev"
        assert sum(1 for r in rows if r["split"] == "test") == n_test
        assert sum(1 for r in rows if r["split"] == "dev") == n_dev
        all_rows.extend(rows)

    # 全局打乱后统一编号 T001…T500
    rng.shuffle(all_rows)
    for i, row in enumerate(all_rows, start=1):
        row["ticket_id"] = f"T{i:03d}"

    columns = [
        "ticket_id", "text", "channel", "split",
        "gold_intent", "gold_sentiment", "gold_urgency", "gold_needs_human",
    ]
    df = pd.DataFrame(all_rows)[columns]
    return df


def save_tickets(df: pd.DataFrame, path: Path = cfg.TICKETS_CSV) -> None:
    """保存到 data/tickets.csv（UTF-8）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    df = generate_data(cfg.SEED)
    save_tickets(df)
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]
    print(f"[OK] 已生成 {len(df)} 条合成工单 -> {cfg.TICKETS_CSV}")
    print(f"     dev={len(dev)} 条, test={len(test)} 条")
    print("\n[各 split 的 intent 分布]")
    print(pd.crosstab(df["gold_intent"], df["split"]).reindex(cfg.INTENTS))
    print("\n[test 集的情绪 / 紧急度 / 是否转人工分布]")
    print("sentiment:", test["gold_sentiment"].value_counts().reindex(cfg.SENTIMENTS).to_dict())
    print("urgency  :", test["gold_urgency"].value_counts().reindex(cfg.URGENCIES).to_dict())
    print("needs_human:", test["gold_needs_human"].value_counts().reindex(cfg.NEEDS_HUMAN).to_dict())
    print("\n[渠道分布]")
    print(df["channel"].value_counts().to_dict())
    print("\n[示例 5 条]")
    for _, r in df.head(5).iterrows():
        print(f"  {r['ticket_id']} [{r['gold_intent']}/{r['gold_sentiment']}/{r['gold_urgency']}/{r['gold_needs_human']}] {r['text']}")
    print(f"\n去重后唯一文本数：{df['text'].nunique()} / {len(df)}")
    print(RULE_DESCRIPTION)


if __name__ == "__main__":
    main()


