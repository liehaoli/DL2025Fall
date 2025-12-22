## 题目一：[对话意图识别]
深度学习课程期末大作业。其中为了便于本地调试，将.ipynb文件转为.py文件，进行训练和测试。

命令为：
```bash
jupyter nbconvert --to script *.ipynb
```

也可以转回去：
```bash
jupyter nbconvert --to notebook your_filename.py
```

由于是本地运行的paddle，可能存在cuddn库的问题，需要查找虚拟环境中的链接文件，并导入，比如：

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/liliehao/workspace/anaconda3/envs/paddle/lib/python3.10/site-packages/nvidia/cudnn/lib
```

训练脚本：
main.py

数据分析脚本：
analyze_data.py



训练日志文件：

record_p5.txt

record_lambda1.txt

record_lambda2.txt

record_lambda5.txt

record_lambda8.txt
