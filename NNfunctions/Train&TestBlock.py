#Train
def train(data_loader,model,criterion,optimizer):
    model.train() #Use if have dropout or normalization

    num_batches=len(data_loader) #60k/32=1875
    num_items=len(data_loader.dataset) #60k

    total_loss=0 #sum each batch
    total_correct=0 #sum each batch

    for data,target in data_loader:
        data=data.to(device)
        target=target.to(device)
        
        optimizer.zero_grad() #clean gradients
        output=model(data) #put 32i

        loss=criterion(output,target) #count and averaging error
        total_loss+=loss.item() #to add a number
        total_correct+=correct(output,target)

        loss.backward() #count gradients
        optimizer.step()

    train_loss=total_loss/num_batches
    accuracy=total_correct/num_items
    print(f"Avg loss{train_loss:7f},accuracy:{accuracy:.2%}")

#If needed 
def correct(output,target):
    predicted_digits=output.argmax(1)
    correct_ones=(predicted_digits==target).type(torch.float)
    return correct_ones.sum().item()

#Evaluation
def test(test_loader,model,criterion):
    model.eval() #Use if have dropout or normalization

    num_batches=len(test_loader) #313
    num_items=len(test_loader.dataset) #10k
    test_loss=0
    total_correct=0

    with torch.no_grad(): #no need to compute and save gradient
        for data,target in test_loader:
            data=data.to(device)
            target=target.to(device)

            output=model(data)

            loss=criterion(output,target)
            test_loss+=loss.item()
            total_correct+=correct(output,target)

        test_loss=test_loss/num_batches
        accuracy=total_correct/num_items

        print(f"Accuracy:{100*accuracy:>0.1f}%,avg loss:{test_loss:>7f}")

#Training
print("Train")
epochs=15
for epoch in range(epochs):
    print(f"Epoch:{epoch+1}")
    
    start_time=time.time() #Time of the start
    
    train(train_loader,model,criterion,optimizer)
    
    end_time=time.time()  #Time of the end
    epoch_duration=end_time-start_time  #Count difference
    print(f"Epoch {epoch+1} finished in {epoch_duration:.2f} seconds\n")


#Test
print()
print("Test")
test(test_loader,model,criterion)
