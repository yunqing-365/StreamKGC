"""
Master Nightly Runner.
Executes ALL baselines, ablations, robustness tests, and sensitivity analyses sequentially.
Perfect for overnight execution.
"""

import subprocess
import logging
import time
from datetime import timedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

def run_task(task_name: str, command: list):
    logger.info(f"\n🚀 STARTING TASK: {task_name}")
    logger.info(f"Command: {' '.join(command)}")
    start_time = time.time()
    try:
        # 使用 check=True 确保任何错误都会被抛出并记录，但不中断主进程（我们在外层捕获）
        subprocess.run(command, check=True)
        elapsed = time.time() - start_time
        logger.info(f"✅ COMPLETED: {task_name} in {str(timedelta(seconds=int(elapsed)))}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ FAILED: {task_name}. Exit code: {e.returncode}")
        return False
    except FileNotFoundError:
        logger.error(f"❌ FAILED: {task_name}. Command not found. Check your paths.")
        return False

def main():
    logger.info("============================================================")
    logger.info("🌙 INITIATING NIGHTLY EXPERIMENT BATCH")
    logger.info("============================================================")
    
    total_start_time = time.time()
    
    # 任务列表：(任务描述, 命令列表)
    tasks = [
        # 1. 传统模型基线 (最快)
        ("Closed-World TKGC Baseline", ["python", "-m", "src.baselines.closed_world_tkgc"]),
        
        # 2. 核心系统统计算法大盘 (包含主网关逻辑，多随机种子)
        ("StreamKGC Main Statistical Eval", ["python", "scripts/run_statistical_eval.py"]),
        
        # 3. 消融实验 (测试残缺系统的表现)
        ("Ablation Studies", ["python", "-m", "src.evaluation.ablation_study"]),
        
        # 4. 抗噪鲁棒性测试 (生成不同噪声并测试)
        ("Noise Robustness Test", ["python", "-m", "src.evaluation.noise_robustness"]),
        
        # 5. 超参敏感性网格搜索 (调整 tau_accept / tau_reject)
        ("Sensitivity Analysis", ["python", "-m", "src.evaluation.sensitivity_analysis"]),
        
        # 6. LLM 基线 (放在最后，因为最耗时，调 API 极多)
        # 注意：如果你的 baseline 脚本名字不一样，请在这里修改
        ("Baseline: Vanilla LLM", ["python", "-m", "src.baselines.vanilla_llm"]),
        ("Baseline: Self-Refine LLM", ["python", "-m", "src.baselines.self_refine_llm"]),
        ("Baseline: Multi-Agent Voting", ["python", "-m", "src.baselines.multi_agent_voting"]),
    ]
    
    success_count = 0
    for name, cmd in tasks:
        if run_task(name, cmd):
            success_count += 1
            
    total_elapsed = time.time() - total_start_time
    
    logger.info("\n============================================================")
    logger.info("🌅 NIGHTLY BATCH COMPLETED")
    logger.info(f"Time Elapsed: {str(timedelta(seconds=int(total_elapsed)))}")
    logger.info(f"Tasks Succeeded: {success_count}/{len(tasks)}")
    logger.info("============================================================")
    
    if success_count < len(tasks):
        logger.warning("⚠️ Some tasks failed. Please check the logs above.")
    else:
        logger.info("🎉 All tasks completed successfully. You are ready to fill in your LaTeX tables!")

if __name__ == "__main__":
    main()