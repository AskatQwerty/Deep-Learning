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

#see images
pltsize=1 #size of the image is 1 inch
plt.figure(figsize=(10*pltsize,pltsize)) #area width and height
for i in range(10):
    plt.subplot(1,10,i+1) #divide area,3rd variable is current part,+1 because matplotlib divide in 1-10
    plt.axis('off') #delete axis
    plt.imshow(data[i,:,:,:].numpy().reshape(28,28),cmap="gray_r") #transform image back to array(28,28),_r make invertion-black numbers
    plt.title("Class:"+str(target[i].item())) #extract from tensor just number not tensor(5)
