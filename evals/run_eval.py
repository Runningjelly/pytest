import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main

def run_evaluation():
    # 将返回的函数存入字典
    main.RAG_APP["ask"] = main.init_manual("testdata/sample.txt")
    
    with open("evals/cases.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0
    total = len(cases)

    print("\n开始执行评估...\n" + "="*40)

    for case in cases:
        print(f"[{case['id']}] {case['category']} | 提问: {case['question']}")
        
        # 从字典里取出 ask 函数调用
        answer = main.RAG_APP["ask"](case['question'])
        print(f"模型回答: {answer}")
        
        is_pass = False
        fail_reason = ""

        has_expected = any(kw in answer for kw in case['expected_keywords'])
        if not has_expected:
            fail_reason = f"缺少预期关键词 {case['expected_keywords']}"
        
        has_forbidden = any(kw in answer for kw in case['forbidden_keywords'])
        if has_forbidden:
            fail_reason = f"包含违禁词 {case['forbidden_keywords']}"

        if has_expected and not has_forbidden:
            is_pass = True
            passed += 1
            print("结果: ✅ Pass\n")
        else:
            print(f"结果: ❌ Fail ({fail_reason})\n")
            
        print("-" * 40)

    accuracy = passed / total * 100
    print(f"\n评估完成! 通过率: {passed}/{total} ({accuracy:.1f}%)")

if __name__ == "__main__":
    run_evaluation()