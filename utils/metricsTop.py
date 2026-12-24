import torch
import numpy as np
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import accuracy_score, f1_score

__all__ = ['MetricsTop']

class MetricsTop():
    def __init__(self, train_mode):
        if train_mode == "regression":
            self.metrics_dict = {
                'MOSI': self.__eval_mosi_regression,
                'MOSEI': self.__eval_mosei_regression,
                'SIMS': self.__eval_sims_regression
            }
        else:
            self.metrics_dict = {
                'MOSI': self.__eval_mosi_classification,
                'MOSEI': self.__eval_mosei_classification,
                'SIMS': self.__eval_sims_classification
            }

    def __eval_mosi_classification(self, y_pred, y_true):
        """
        {
            "Negative": 0,
            "Neutral": 1,
            "Positive": 2   
        }
        """
        y_pred = y_pred.cpu().detach().numpy()
        y_true = y_true.cpu().detach().numpy()
        # three classes
        y_pred_3 = np.argmax(y_pred, axis=1)
        Mult_acc_3 = accuracy_score(y_pred_3, y_true)
        F1_score_3 = f1_score(y_true, y_pred_3, average='weighted')
        # two classes 
        y_pred = np.array([[v[0], v[2]] for v in y_pred])
        # with 0 (<= 0 or > 0)
        y_pred_2 = np.argmax(y_pred, axis=1)
        y_true_2 = []
        for v in y_true:
            y_true_2.append(0 if v <= 1 else 1)
        y_true_2 = np.array(y_true_2)
        Has0_acc_2 = accuracy_score(y_pred_2, y_true_2)
        Has0_F1_score = f1_score(y_true_2, y_pred_2, average='weighted')
        # without 0 (< 0 or > 0)
        non_zeros = np.array([i for i, e in enumerate(y_true) if e != 1])
        y_pred_2 = y_pred[non_zeros]
        y_pred_2 = np.argmax(y_pred_2, axis=1)
        y_true_2 = y_true[non_zeros]
        Non0_acc_2 = accuracy_score(y_pred_2, y_true_2)
        Non0_F1_score = f1_score(y_true_2, y_pred_2, average='weighted')

        eval_results = {
            "Has0_acc_2":  round(Has0_acc_2, 4),
            "Has0_F1_score": round(Has0_F1_score, 4),
            "Non0_acc_2":  round(Non0_acc_2, 4),
            "Non0_F1_score": round(Non0_F1_score, 4),
            "Acc_3": round(Mult_acc_3, 4),
            "F1_score_3": round(F1_score_3, 4)
        }
        return eval_results
    
    def __eval_mosei_classification(self, y_pred, y_true):
        return self.__eval_mosi_classification(y_pred, y_true)

    def __eval_sims_classification(self, y_pred, y_true):
        return self.__eval_mosi_classification(y_pred, y_true)

    def __multiclass_acc(self, y_pred, y_true):
        """
        Compute the multiclass accuracy w.r.t. groundtruth

        :param preds: Float array representing the predictions, dimension (N,)
        :param truths: Float/int array representing the groundtruth classes, dimension (N,)
        :return: Classification accuracy
        """
        #np.round()：将预测值和真实值四舍五入为最接近的整数
        #np.round(y_pred) == np.round(y_true)：将四舍五入后的预测值与四舍五入后的真实值进行逐元素比较。如果两个值相同，返回 True，否则返回 False。True 在计算时被当作 1，False 被当作 0。
        #np.sum()：对比较结果进行求和，得到预测正确的样本数量
        #len(y_true)：真实标签的样本数量
        return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))
        #通过将预测正确的样本数量除以总样本数量，得到预测的准确率（accuracy）。该值是一个介于 0 到 1 之间的浮动数，表示预测正确的比例

    def __eval_mosei_regression(self, y_pred, y_true, exclude_zero=False):#exclude_zero：是否排除零值进行评估（在这个方法中并没有实际用到）。可能是为了后续扩展而预留的参数。
        test_preds = y_pred.view(-1).cpu().detach().numpy()#模型的预测结果y_pred.view(-1)：将 y_pred 转换为一维张量（类似于展平数组）。cpu()：将张量从 GPU 移到 CPU。detach()：切断计算图的连接，使得张量不再参与梯度计算（即不再跟踪反向传播）。numpy()：将 PyTorch 张量转换为 NumPy 数组，以便于使用 NumPy 函数进行计算
        test_truth = y_true.view(-1).cpu().detach().numpy()#实际的真实标签

        test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)#np.clip(array, a_min, a_max)：将数组 array 中的元素限制在 a_min 和 a_max 之间。如果数组中的值小于 a_min，则替换为 a_min；如果大于 a_max，则替换为 a_max。
        test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
        test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
        test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)
        test_preds_a3 = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth_a3 = np.clip(test_truth, a_min=-1., a_max=1.)

        mae = np.mean(np.absolute(test_preds - test_truth)) #计算平均绝对误差（Mean Absolute Error），即预测值和真实值的绝对误差的平均值。  # Average L1 distance between preds and truths#MAE（平均绝对误差）
        corr = np.corrcoef(test_preds, test_truth)[0][1]#计算预测值和真实值之间的皮尔逊相关系数（Pearson Correlation)
        mult_a7 = self.__multiclass_acc(test_preds_a7, test_truth_a7)#基于区间 [a_min, a_max] 将预测值和真实值分成几个类别，然后计算准确率。这里分别计算了三个区间（[-3, 3]、[-2, 2] 和 [-1, 1]）的准确率。
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)
        
        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])#选取所有非零的真实值（e != 0)
        non_zeros_binary_truth = (test_truth[non_zeros] > 0)#将非零真实值转换为二分类标签，如果大于 0，则为 True，否则为 False。
        non_zeros_binary_preds = (test_preds[non_zeros] > 0)#：将非零预测值转换为二分类标签

        non_zeros_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)#计算非零值的分类准确率
        non_zeros_f1_score = f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average='weighted')#计算非零值的 F1 分数，使用 weighted 平均方法

        
        binary_truth = (test_truth >= 0)#将所有预测值和真实值转换为二分类标签（大于等于 0 为 True，否则为 False）
        binary_preds = (test_preds >= 0)
        acc2 = accuracy_score(binary_preds, binary_truth)#计算二分类准确率。
        f_score = f1_score(binary_truth, binary_preds, average='weighted')#计算二分类的 F1 分数
        
        eval_results = {
            "Has0_acc_2":  round(acc2, 4),#二分类准确率（含零值的情况下）
            "Has0_F1_score": round(f_score, 4),#含零值的 F1 分数
            "Non0_acc_2":  round(non_zeros_acc2, 4),#非零值的二分类准确率
            "Non0_F1_score": round(non_zeros_f1_score, 4),#非零值的 F1 分数
            "Mult_acc_5": round(mult_a5, 4),#[−2, 2] 区间内的多分类准确率
            "Mult_acc_7": round(mult_a7, 4),#[−3, 3] 区间内的多分类准确率
            "MAE": round(mae, 4),#平均绝对误差
            "Corr": round(corr, 4)#皮尔逊相关系数
        }
        return eval_results


    def __eval_mosi_regression(self, y_pred, y_true):
        return self.__eval_mosei_regression(y_pred, y_true)

    def __eval_sims_regression(self, y_pred, y_true):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()
        test_preds = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth = np.clip(test_truth, a_min=-1., a_max=1.)

        # two classes{[-1.0, 0.0], (0.0, 1.0]}
        ms_2 = [-1.01, 0.0, 1.01]
        test_preds_a2 = test_preds.copy()
        test_truth_a2 = test_truth.copy()
        for i in range(2):
            test_preds_a2[np.logical_and(test_preds > ms_2[i], test_preds <= ms_2[i+1])] = i
        for i in range(2):
            test_truth_a2[np.logical_and(test_truth > ms_2[i], test_truth <= ms_2[i+1])] = i

        # three classes{[-1.0, -0.1], (-0.1, 0.1], (0.1, 1.0]}
        ms_3 = [-1.01, -0.1, 0.1, 1.01]
        test_preds_a3 = test_preds.copy()
        test_truth_a3 = test_truth.copy()
        for i in range(3):
            test_preds_a3[np.logical_and(test_preds > ms_3[i], test_preds <= ms_3[i+1])] = i
        for i in range(3):
            test_truth_a3[np.logical_and(test_truth > ms_3[i], test_truth <= ms_3[i+1])] = i
        
        # five classes{[-1.0, -0.7], (-0.7, -0.1], (-0.1, 0.1], (0.1, 0.7], (0.7, 1.0]}
        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        test_preds_a5 = test_preds.copy()
        test_truth_a5 = test_truth.copy()
        for i in range(5):
            test_preds_a5[np.logical_and(test_preds > ms_5[i], test_preds <= ms_5[i+1])] = i
        for i in range(5):
            test_truth_a5[np.logical_and(test_truth > ms_5[i], test_truth <= ms_5[i+1])] = i
 
        mae = np.mean(np.absolute(test_preds - test_truth))   # Average L1 distance between preds and truths
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a2 = self.__multiclass_acc(test_preds_a2, test_truth_a2)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)
        f_score = f1_score(test_truth_a2, test_preds_a2, average='weighted')

        eval_results = {
            "Mult_acc_2": mult_a2,
            "Mult_acc_3": mult_a3,
            "Mult_acc_5": mult_a5,
            "F1_score": f_score,
            "MAE": mae,
            "Corr": corr, # Correlation Coefficient
        }
        return eval_results
    
    def getMetics(self, datasetName):
        return self.metrics_dict[datasetName.upper()]