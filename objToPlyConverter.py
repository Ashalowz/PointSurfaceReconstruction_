import numpy as np

def obj_to_ply_points(obj_path, ply_path):
    vertices = []
    
    # Чтение вершин из OBJ-файла
    with open(obj_path, 'r') as obj_file:
        for line in obj_file:
            if line.startswith('v '):  # Обрабатываем только строки с вершинами
                parts = line.split()
                vertex = [float(parts[1]), float(parts[2]), float(parts[3])]
                vertices.append(vertex)
    
    # Преобразование в numpy array
    points = np.array(vertices)
    
    # Запись в PLY-файл
    with open(ply_path, 'w') as ply_file:
        # Заголовок PLY
        ply_file.write("ply\n")
        ply_file.write("format ascii 1.0\n")
        ply_file.write(f"element vertex {len(points)}\n")
        ply_file.write("property float x\n")
        ply_file.write("property float y\n")
        ply_file.write("property float z\n")
        ply_file.write("end_header\n")
        
        # Данные вершин
        for point in points:
            ply_file.write(f"{point[0]} {point[1]} {point[2]}\n")

if __name__ == "__main__":
    input_obj = "model.obj"   # Укажите путь к исходному файлу
    output_ply = "points.ply" # Укажите путь для сохранения
    
    obj_to_ply_points(input_obj, output_ply)
    print(f"Конвертация завершена: {output_ply}")