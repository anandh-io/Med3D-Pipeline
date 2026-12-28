set(MODULE_NAME Med3DPipeline)
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_NAME}.py
  RESOURCES Resources/Icons/${MODULE_NAME}.png
  WITH_GENERIC_TESTS
)
