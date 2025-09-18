from sklearn.datasets import load_digits
dataset = load_digits()

data = dataset.data
images = dataset.images
target = dataset.target

print('data shape: ',data.shape)
print('image shape: ',images.shape)
print('target shape: ',target.shape)

print(data[1000])
print(images[1000])
print(target[1000])

from sklearn.model_selection import train_test_split
train_data,test_data,train_target,test_target =train_test_split(data,target,train_size=0.2)

from sklearn.neighbors import KneighborsClassifier
#from sklearn.svm import SVC
#import KNN Algorithm

algorithm = KneighborsClassifier(n_neighbors=3)
#algorithm=SVC()
#New KNN Algorithm (object)

algorithm.fit(train_data,train_target)
#training the KNN Algorithm

print('train data size: ',train_data.shape)
print('test data size: ', test_data.shape)

predicted_target = algorithm.oredict(test_data)

print("Actual Target : ", test_target)
print('predicted Target: ',predicted_target)

from sklearn.metrics import accuracy_score
ac=accuracy_score(test_target,predicted_target)
print('Accuracy: ',ac)

import joblib
joblib.dump(algorithm,'KNN-digits.sav')