from PIL import Image
import os

save_dir = os.path.join('data','known_faces','test_user')
os.makedirs(save_dir, exist_ok=True)
img = Image.new('RGB', (200,200), (128,128,128))
fn = os.path.join(save_dir, '20260517_000000.jpg')
img.save(fn)
print('Created test face image at', fn)
