DATA_PATH       = "data/creditcard.csv"
N_FEATURES      = 30
TEST_SIZE       = 0.15
VAL_SIZE        = 0.15
USE_SMOTE       = True
RANDOM_SEED     = 42

HIDDEN_DIMS     = [128, 64, 32]
DROPOUT         = 0.3

EPOCHS          = 50
BATCH_SIZE      = 256
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
PATIENCE        = 10

CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
PLOT_DIR        = "outputs/plots"
LOG_DIR         = "outputs/logs"
