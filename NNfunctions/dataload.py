#load data
batch_size=512
data_dir='./MNIST' #where to store dataset

train_dataset=datasets.MNIST(data_dir,train=True,download=False,transform=ToTensor()) #MNIST(0-9),take train part,[1,28,28]
test_dataset=datasets.MNIST(data_dir,train=False,transform=ToTensor()) # [32,1,28,28],[32]

train_loader=DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)
test_loader=DataLoader(dataset=test_dataset,batch_size=batch_size,shuffle=True)

for (data, target) in train_loader:
    print('data:', data.size(), 'type:', data.type())
    print('target:', target.size(), 'type:', target.type())
    break
