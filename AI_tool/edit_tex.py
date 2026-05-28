# -*- coding: utf-8 -*-
"""
用于编辑LaTeX文件的工具脚本
"""
import re

def simplify_q2_validation():
    """继续精简Q2：删除冗余图表和文字"""
    
    file_path = r"E:\MCM\2026美赛论文\main\sections\4.Models.tex"
    
    # 读取文件
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份原文件
    backup_path = r"E:\MCM\AI_tool\4.Models.tex.backup2"
    with open(backup_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"已备份原文件至: {backup_path}")
    
    original_len = len(content.split('\n'))
    
    # 1. 删除tab:q2_validity表格和相关文字
    # 从 "表\ref{tab:q2_validity}汇总" 到表格结束
    pattern1 = r'表\\ref\{tab:q2_validity\}汇总了模型有效性的核心检验指标。\s*\\begin\{table\}.*?\\end\{table\}\s*'
    content = re.sub(pattern1, '', content, flags=re.DOTALL)
    
    # 2. 删除fig:q2_robustness图和相关文字
    # 从 "图\ref{fig:q2_robustness}" 到 figure结束
    pattern2 = r'图\\ref\{fig:q2_robustness\}展示了参数扰动对TTE的影响。\s*\\begin\{figure\}.*?\\end\{figure\}\s*'
    content = re.sub(pattern2, '', content, flags=re.DOTALL)
    
    # 3. 删除"极端场景测试" paragraph（与鲁棒性分析重复）
    pattern3 = r'\\paragraph\{极端场景测试\}.*?(?=\\subsubsection\{模型优缺点评价\})'
    content = re.sub(pattern3, '\n', content, flags=re.DOTALL)
    
    # 4. 压缩"验证局限性说明"（删除空的小节）
    pattern4 = r'\\subsubsection\{验证局限性说明\}\s*\\label\{subsubsec:q2_validation_limitation\}\s*\\textbf\{需要特别说明的是\}：\s*'
    content = re.sub(pattern4, '', content, flags=re.DOTALL)
    
    # 5. 合并模型检验与改进的小节标题（有效性检验+鲁棒性分析合并）
    # 删除空的子小节结构
    pattern5 = r'\\subsection\{模型检验与改进\}\s*\\label\{subsec:q2_model_validation\}\s*\\subsubsection\{有效性检验\}\s*\\label\{subsubsec:q2_validity\}\s*'
    content = re.sub(pattern5, r'\\subsection{模型有效性检验与鲁棒性分析}\n\\label{subsec:q2_model_validation}\n\n', content, flags=re.DOTALL)
    
    # 6. 删除空的"鲁棒性分析"标题
    pattern6 = r'\\subsubsection\{鲁棒性分析\}\s*\\label\{subsubsec:q2_robustness\}\s*'
    content = re.sub(pattern6, '', content, flags=re.DOTALL)
    
    # 7. 精简"鲁棒性量化结果"为一段文字
    old_robust = r'\\paragraph\{鲁棒性量化结果\}\s*\\begin\{itemize\}.*?\\end\{itemize\}'
    new_robust = r'''\\paragraph{鲁棒性量化}
电池容量与SOH的$\\pm$10\\%扰动导致相应的$\\pm$10\\%TTE变化（线性响应）。温度是最敏感的环境因素：\\textbf{-20°C极端低温导致59\\%续航损失}，解释了"冬天手机续航差"的现象。10\\%输入噪声仅导致10.44\\%输出变异系数，噪声放大系数$\\approx$1.0，表明模型具有良好的鲁棒性。'''
    content = re.sub(old_robust, new_robust, content, flags=re.DOTALL)
    
    # 写回文件
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    new_len = len(content.split('\n'))
    print(f"精简完成！从 {original_len} 行减少到 {new_len} 行（减少 {original_len - new_len} 行）")
    print("- 已删除: tab:q2_validity (模型有效性检验表)")
    print("- 已删除: fig:q2_robustness (鲁棒性扰动图)")
    print("- 已删除: 极端场景测试段落")
    print("- 已压缩: 鲁棒性量化结果")
    print("- 已合并: 模型检验小节结构")

if __name__ == "__main__":
    simplify_q2_validation()
