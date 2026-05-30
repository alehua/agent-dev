from llama_index.core.schema import Document

use_token_splitter = False
use_sentence_splitter = False
use_sentence_window_splitter = False

doc = Document(
    text=("""
    ### 第七条 事假  
    1. 员工因私事必须本人处理的，可申请事假。  
    2. 事假需提前申请并获直属主管批准，紧急情况可事后补办手续。  
    3. 事假为无薪假，按日扣除相应工资。  
    4. 每月事假原则上不超过3天，全年累计不超过15天，特殊情况需经人力资源部及公司领导审批。
    """
    ),
    metadata={"title": "Vacation Questions"}
)

# use_token_splitter 切片
if use_token_splitter:
    from llama_index.core.node_parser import TokenTextSplitter
    from llama_index.core.schema import Document
    splitter = TokenTextSplitter(
        chunk_size=32,
        chunk_overlap=4,
        separator="\n"
    )
    nodes = splitter.get_nodes_from_documents([doc])
    for node in nodes:
        print(node.text)
        print(node.metadata)

if use_sentence_splitter:
    from llama_index.core.node_parser import SentenceSplitter
    # 句子切分： 比较好可解释性强
    sentence_splitter = SentenceSplitter(
        chunk_size=200,
        chunk_overlap=50
    )
    # Got a larger chunk overlap (50) than chunk size (10), should be smaller.
    nodes = sentence_splitter.get_nodes_from_documents([doc])
    for node in nodes:
        print(node.text)
    """
    ### 第七条 事假  
    1. 员工因私事必须本人处理的，可申请事假。  
    2. 事假需提前申请并获直属主管批准，紧急情况可事后补办手续。  
    3. 事假为无薪假，按日扣除相应工资。  
    4. 每月事假原则上不超过3天，全年累计不超过15天，特殊情况需经人力资源部及公司领导审批。
    {'title': 'Vacation Questions'}
    """

if use_sentence_window_splitter:
    from llama_index.core.node_parser import SentenceWindowNodeParser
    sentence_window_splitter = SentenceWindowNodeParser.from_defaults(
        window_size=1, # 前后各取几句
        window_metadata_key="window",
        original_text_metadata_key="original_text"
    )
    # 句子窗口切片
    nodes = sentence_window_splitter.get_nodes_from_documents([doc])
    for node in nodes:
        print(node.text)
        print("window:", node.metadata["window"])
        print("original_text:", node.metadata["original_text"])
        print("------------------")
        

# ================================================================
# PP-OCRv5 Demo: 验证 OCRResult / PPOCRv5Loader / PPOCRv5Reader
# ================================================================
#
# 使用方法：
#   1. 准备一张图片，放到项目根目录，例如 ./data/sample.png
#   2. 修改下方的 IMAGE_PATH 为实际图片路径
#   3. 运行：python llama_parse.py
#
# 首次运行会自动下载 PP-OCRv5 模型到 ~/.paddlex/official_models/


        